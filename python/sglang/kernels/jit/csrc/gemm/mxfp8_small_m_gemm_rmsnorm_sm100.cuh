// q_b with the q_a RMSNorm + MXFP8 1x32 quant folded into its prologue (GLM / DeepSeek MLA decode, K = q_lora_rank
// = 2048, 1..16 rows): out[m, n] = sum_k quant(rmsnorm(x)[m, k]) * w[n, k], removing the standalone
// dual_rmsnorm_mxfp8_g32 launch (and its kernel boundary) between q_a and q_b.
//
// Same tcgen05 mainloop as mxfp8_small_m_gemm_sm100 (128-row weight tiles, split-K over a cluster, DSM reduce,
// weights + scales bulk-loaded before the PDL wait), except the activation operand: instead of a TMA load of a
// pre-quantized x, the four epilogue warps (idle until the accumulator is ready) load the bf16 pre-norm rows after
// the PDL wait, each CTA computes every row's full sum of squares redundantly (4 KB per row from L2, no cross-CTA
// exchange), normalizes and quantizes its own K range and writes it as the 128B-swizzled K-major operand plus the
// 512-byte scale atoms the MMA reads, then arrives on one barrier.
//
// Bit-exactness: the quantized operand (e4m3 bytes and UE8M0 scales) is bit-identical to
// fused_dual_rmsnorm_mxfp8_g32's q output (decode schedule for D = 2048: 64 threads per row, two 32-byte vectors per
// thread, even/odd fp32 accumulators, a 32-lane butterfly per warp, then 0 + warp0 + warp1). Each lane plays
// threads `lane` and `lane + 32` of that schedule. So the result equals stock norm -> mxfp8_small_m_gemm_sm100 with
// the same (tok, stages, split_k) bit for bit.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>
#include <sgl_kernel/quantization/mxfp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "mxfp8_small_m_gemm_sm100.cuh"
#include <cuda.h>

namespace sglang {

namespace device::mxfp8_small_m_gemm_rmsnorm {

using namespace device::mxfp8_small_m_gemm;

inline constexpr uint32_t kK = 2048;               // q_lora_rank
inline constexpr uint32_t kKTiles = kK / kBlock;   // 16
inline constexpr uint32_t kVecElems = 16;          // the stock norm's 32-byte vector
inline constexpr uint32_t kSets = kK / (32u * kVecElems);  // 4: lane l holds vectors 32 s + l, s = 0..3
// One prologue warp per row: warps 0-3 (then the epilogue) and kTok - 4 extra warps after the TMA / MMA warps.
template <uint32_t kTok>
inline constexpr uint32_t kNdThreads = (kTok + 2u) * 32u;

struct Params {
  const uint8_t* __restrict__ w_sf;
  const bf16_t* __restrict__ x;      // [M, 2048] pre-norm q_a (bf16), row stride x_stride
  const bf16_t* __restrict__ gamma;  // [2048]
  bf16_t* __restrict__ out;
  uint32_t x_stride;
  uint32_t out_stride;
  uint32_t num_tokens;
  uint32_t num_out;
  float eps;
};

template <uint32_t kTok, uint32_t kStages>
struct Smem {
  alignas(1024) uint8_t w[kStages][kWRows * kBlock];
  alignas(1024) uint8_t x[kStages][kTok * kBlock];
  alignas(128) uint8_t sfa[kStages][kAtomBytes];
  alignas(128) uint8_t sfb[kStages][kAtomBytes];
  alignas(16) float4 recv[3][kTok / 4][kWRows];  // split-K push reduce: the leader's receive slots, peer sk at [sk - 1]
  alignas(8) uint64_t full[kStages];
  uint64_t red_full;
  uint64_t x_full;
  uint64_t tmem_done;
  uint32_t tmem_base;
};

SGL_DEVICE bf16x2_t as_bf16x2(uint32_t u) {
  return *reinterpret_cast<const bf16x2_t*>(&u);
}

SGL_DEVICE uint32_t as_u32(bf16x2_t v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

// The CTA's activation operand: RMSNorm (stock q path, bit for bit) -> MXFP8 1x32 -> smem.x / smem.sfb of stages
// [0, k_count), K tile k_start + i in stage i.
template <uint32_t kTok, uint32_t kStages, uint32_t kSplitK, bool kUsePDL>
SGL_DEVICE void build_x_operand(Smem<kTok, kStages>& smem, const Params& p, uint32_t sk, uint32_t pw, uint32_t lane) {
  constexpr uint32_t kOwnSets = kSets / kSplitK;  // vector sets in this CTA's K range
  constexpr uint32_t kRowsPerWarp = 1u;
  constexpr float kInvDim = 1.0f / static_cast<float>(kK);
  const uint32_t set0 = sk * kOwnSets;
  const uint32_t k_start = sk * (kKTiles / kSplitK);
  const uint32_t tid = pw * 32u + lane;
  const uint32_t row = pw;  // this warp's row (rows >= num_tokens: zero operand, scale 0, as stock's padding)

  // Scale atoms: zero every word that holds no row < kTok (row r < 32 owns word 4 r; rows >= kTok read as 0 = stock's
  // zero-padded rows). Real scales are byte stores into words 4 r, r < kTok, by other threads: no overlap.
  if (tid < 128u) {
#pragma unroll
    for (uint32_t s = 0; s < kKTiles / kSplitK; ++s) {
      if (!((tid & 3u) == 0u && (tid >> 2) < kTok)) {
        reinterpret_cast<uint32_t*>(smem.sfb[s])[tid] = 0u;
      }
    }
  }
  if (row >= p.num_tokens) {
#pragma unroll
    for (uint32_t so = 0; so < kOwnSets; ++so) {
      const uint32_t vec = (set0 + so) * 32u + lane;
      const uint32_t stage = vec / 8u - k_start;
      const uint32_t chunk = vec % 8u;
      *reinterpret_cast<uint4*>(smem.x[stage] + row * kBlock + ((chunk ^ (row & 7u)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      if ((lane & 1u) == 0u) smem.sfb[stage][row * 16u + (chunk >> 1)] = 0u;
    }
    ptx::fence_proxy_async_shared();
    ptx::mbar_arrive(&smem.x_full);
    return;
  }

  // gamma of the own vectors (does not depend on the primary)
  uint4 g[kOwnSets][2];
#pragma unroll
  for (uint32_t so = 0; so < kOwnSets; ++so) {
    const uint4* gp = reinterpret_cast<const uint4*>(p.gamma + ((set0 + so) * 32u + lane) * kVecElems);
    g[so][0] = __ldg(gp);
    g[so][1] = __ldg(gp + 1);
  }

  PDLWaitPrimary<kUsePDL>();

  // every row's four vectors (rows >= num_tokens: zeros -> all-zero quant with scale 0, as stock's padding)
  uint4 xv[kRowsPerWarp][kSets][2];
#pragma unroll
  for (uint32_t i = 0; i < kRowsPerWarp; ++i) {
    const uint32_t r = row + kTok * i;
#pragma unroll
    for (uint32_t s = 0; s < kSets; ++s) {
      const uint4* src = reinterpret_cast<const uint4*>(p.x + size_t(r) * p.x_stride + (s * 32u + lane) * kVecElems);
      xv[i][s][0] = __ldcg(src);
      xv[i][s][1] = __ldcg(src + 1);
    }
  }

#pragma unroll
  for (uint32_t i = 0; i < kRowsPerWarp; ++i) {
    const uint32_t r = row + kTok * i;
    // stock thread t = lane: vectors lane (set 0), 64 + lane (set 2); thread t = 32 + lane: sets 1, 3
    float part[2];
#pragma unroll
    for (uint32_t vt = 0; vt < 2; ++vt) {
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
      for (uint32_t it = 0; it < 2; ++it) {
        const uint32_t s = vt + 2u * it;
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
          const uint32_t wv[4] = {xv[i][s][h].x, xv[i][s][h].y, xv[i][s][h].z, xv[i][s][h].w};
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const bf16x2_t e = as_bf16x2(wv[j]);
            acc0 = math::fma_f32_bf16(e.x, e.x, acc0);
            acc1 = math::fma_f32_bf16(e.y, e.y, acc1);
          }
        }
      }
      part[vt] = warp::reduce_sum<32>(acc0 + acc1);
    }
    float sum = 0.0f;
    sum += part[0];
    sum += part[1];
    const float rs = math::rsqrt(sum * kInvDim + p.eps);

#pragma unroll
    for (uint32_t so = 0; so < kOwnSets; ++so) {
      const uint32_t s = set0 + so;
      bf16x2_t y[8];
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t wv[4] = {xv[i][s][h].x, xv[i][s][h].y, xv[i][s][h].z, xv[i][s][h].w};
        const uint32_t gw[4] = {g[so][h].x, g[so][h].y, g[so][h].z, g[so][h].w};
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const bf16x2_t e = as_bf16x2(wv[j]);
          const bf16x2_t gg = as_bf16x2(gw[j]);
          const fp32x2_t sc{math::fma_f32_bf16(e.x, gg.x, -0.0f) * rs, math::fma_f32_bf16(e.y, gg.y, -0.0f) * rs};
          y[h * 4 + j] = cast<bf16x2_t>(sc);
        }
      }
      bf16x2_t amax2 = math::abs(y[0]);
#pragma unroll
      for (uint32_t j = 1; j < 8; ++j) {
        amax2 = math::max(amax2, math::abs(y[j]));
      }
      const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<2>(amax2));
      const float amax = math::max(amax2_f.x, amax2_f.y);
      float qs;
      const uint8_t sf = device::mxfp8::ue8m0_scale_from_amax(amax, qs);
      uint32_t q4[4];
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto v0 = cast<fp32x2_t>(y[2 * j]);
        const auto v1 = cast<fp32x2_t>(y[2 * j + 1]);
        const fp8x2_e4m3_t q0{fp32x2_t{v0.x * qs, v0.y * qs}};
        const fp8x2_e4m3_t q1{fp32x2_t{v1.x * qs, v1.y * qs}};
        q4[j] = uint32_t(*reinterpret_cast<const uint16_t*>(&q0)) |
                (uint32_t(*reinterpret_cast<const uint16_t*>(&q1)) << 16);
      }
      const uint32_t vec = s * 32u + lane;           // global 16-element vector
      const uint32_t stage = vec / 8u - k_start;      // local K tile
      const uint32_t chunk = vec % 8u;                // 16-byte chunk of the 128-byte row
      uint8_t* dst = smem.x[stage] + r * kBlock + ((chunk ^ (r & 7u)) << 4);
      *reinterpret_cast<uint4*>(dst) = make_uint4(q4[0], q4[1], q4[2], q4[3]);
      if ((lane & 1u) == 0u) {
        smem.sfb[stage][r * 16u + (chunk >> 1)] = sf;
      }
    }
  }
  ptx::fence_proxy_async_shared();
  ptx::mbar_arrive(&smem.x_full);
}

template <uint32_t kTok, uint32_t kStages, uint32_t kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(kNdThreads<kTok>, 1)
    mxfp8_small_m_gemm_rmsnorm_kernel(const __grid_constant__ CUtensorMap w_map, const Params p) {
  static_assert(kTok == 8 || kTok == 16);
  static_assert(kSplitK == 1 || kSplitK == 2 || kSplitK == 4, "warp-uniform K ranges: split_k 1, 2 or 4");
  static_assert(kStages * kSplitK >= kKTiles, "every K tile of the CTA in its own stage");
  using S = Smem<kTok, kStages>;
  constexpr uint32_t kSfBase = 16u;
  constexpr uint32_t kTmemCols = get_tmem_cols(kSfBase + 8 * kStages);
  constexpr uint32_t kStageTx = kWRows * kBlock + kAtomBytes;
  constexpr uint32_t kCount = kKTiles / kSplitK;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  S& smem = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane_id = get_lane_id();

  const uint32_t sk = blockIdx.x;
  const uint32_t w_tile = blockIdx.y;
  const uint32_t k_start = sk * kCount;
  const auto w_row = static_cast<int32_t>(w_tile * kWRows);
  const uint8_t* w_sf_base = p.w_sf + (size_t(w_tile) * kKTiles + k_start) * kAtomBytes;

  if (warp_id == WARP_MMA) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == WARP_TMA && lane_id == 0) {
    for (uint32_t s = 0; s < kCount; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
    }
    ptx::mbar_init(&smem.x_full, kTok * 32u);
    ptx::mbar_init(&smem.tmem_done, 1);
    if constexpr (kSplitK > 1) {
      ptx::mbar_init(&smem.red_full, 1);
      if (sk == 0) ptx::mbar_arrive_expect_tx(&smem.red_full, (kSplitK - 1u) * kTok * kWRows * 4u);
    }
    ptx::fence_barrier_init();
    ptx::prefetch_tensormap(&w_map);
    // the whole weight K range, before the dependency wait
    for (uint32_t i = 0; i < kCount; ++i) {
      const auto k0 = static_cast<int32_t>((k_start + i) * kBlock);
      ptx::mbar_arrive_expect_tx(&smem.full[i], kStageTx);
      tma_load_2d_evict_first(ptx::to_shared(smem.w[i]), &w_map, k0, w_row, &smem.full[i]);
      ptx::cp_async_bulk_g2s(smem.sfa[i], w_sf_base + size_t(i) * kAtomBytes, kAtomBytes, &smem.full[i]);
    }
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  // split-K push reduce: peers st.async into the leader only after this cluster phase (its red_full initialized)
  if constexpr (kSplitK > 1) barrier_cluster_arrive_relaxed();

  if (warp_id > WARP_MMA) {
    build_x_operand<kTok, kStages, kSplitK, kUsePDL>(smem, p, sk, warp_id - 2u, lane_id);
  } else if (warp_id == WARP_TMA) {
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
  } else if (warp_id == WARP_MMA) {
    const auto idesc = Desc::make_instr_desc_mxf8<kWRows, kTok>();
    ptx::mbar_wait_parity(&smem.x_full, 0);
    for (uint32_t i = 0; i < kCount; ++i) {
      ptx::mbar_wait_parity(&smem.full[i], 0);
      tcgen05::fence_after_thread_sync();
      if (warp::elect_one_lane()) {
        const uint32_t sf_col_a = tmem_base + kSfBase + i * 8u;
        const uint32_t sf_col_b = sf_col_a + 4u;
        tcgen05::cp_32x128b_warpx4(sf_col_a, Desc::make_desc_sf_chunk(smem.sfa[i]).bits);
        tcgen05::cp_32x128b_warpx4(sf_col_b, Desc::make_desc_sf_chunk(smem.sfb[i]).bits);
        const auto a0 = Desc::make_desc_kmajor_sw128(smem.w[i]);
        const auto b0 = Desc::make_desc_kmajor_sw128(smem.x[i]);
#pragma unroll
        for (uint32_t kk = 0; kk < 4; ++kk) {
          tcgen05::mma_mxf8_ss(
              tmem_base,
              a0.advance_bytes(kk * 32u).bits,
              b0.advance_bytes(kk * 32u).bits,
              idesc.with_sf_id(kk).bits,
              sf_col_a,
              sf_col_b,
              (i | kk) != 0);
        }
      }
    }
    if (warp::elect_one_lane()) {
      tcgen05::commit(&smem.tmem_done);
    }
  } else {
    build_x_operand<kTok, kStages, kSplitK, kUsePDL>(smem, p, sk, warp_id, lane_id);

    ptx::mbar_wait_parity(&smem.tmem_done, 0);
    tcgen05::fence_after_thread_sync();
    float acc[kTok];
    tcgen05::ld_32x32b<kTok>(tmem_base + ((warp_id * 32u) << 16), acc);
    tcgen05::wait_ld();

    const uint32_t row_in_tile = warp_id * 32u + lane_id;
    const uint32_t n = w_tile * kWRows + row_in_tile;
    if constexpr (kSplitK == 1) {
      if (n < p.num_out) {
#pragma unroll
        for (uint32_t j = 0; j < kTok; ++j) {
          if (j < p.num_tokens) p.out[size_t(j) * p.out_stride + n] = cast<bf16_t, fp32_t>(acc[j]);
        }
      }
    } else {
      // push: every peer st.asyncs its partial into the leader's recv slot (completing on the leader's red_full);
      // the leader sums r = 1, 2, .. in mxfp8_small_m_gemm_sm100's order (bit-identical q_b). No cluster barrier after
      // the MMAs: the leader waits for every byte addressed to it, peers exit after their stores.
      barrier_cluster_wait_acquire();  // the leader's red_full is initialized (arrive after the init)
      if (sk != 0) {
        const uint32_t bar = mapa_shared(ptx::to_shared(&smem.red_full), 0u);
#pragma unroll
        for (uint32_t c = 0; c < kTok / 4u; ++c) {
          ptx::st_async_16B(
              mapa_shared(ptx::to_shared(&smem.recv[sk - 1u][c][row_in_tile]), 0u),
              make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]),
              bar);
        }
      } else {
        ptx::mbar_wait_parity_cluster(&smem.red_full, 0);
#pragma unroll
        for (uint32_t r = 1; r < kSplitK; ++r) {
#pragma unroll
          for (uint32_t c = 0; c < kTok / 4u; ++c) {
            const float4 v = smem.recv[r - 1u][c][row_in_tile];
            acc[4 * c + 0] += v.x;
            acc[4 * c + 1] += v.y;
            acc[4 * c + 2] += v.z;
            acc[4 * c + 3] += v.w;
          }
        }
        if (n < p.num_out) {
#pragma unroll
          for (uint32_t j = 0; j < kTok; ++j) {
            if (j < p.num_tokens) p.out[size_t(j) * p.out_stride + n] = cast<bf16_t, fp32_t>(acc[j]);
          }
        }
      }
    }
  }

  if constexpr (kSplitK > 1) {
    if (warp_id >= WARP_TMA) {
      barrier_cluster_wait_acquire();
    }
  }

  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

}  // namespace device::mxfp8_small_m_gemm_rmsnorm

template <uint32_t kTok, uint32_t kStages, uint32_t kSplitK, bool kUsePDL>
void mxfp8_small_m_gemm_rmsnorm(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gamma,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView w_scale,
    double eps) {
  using namespace host;
  namespace nd = device::mxfp8_small_m_gemm_rmsnorm;
  using device::mxfp8_small_m_gemm::kAtomBytes;
  using device::mxfp8_small_m_gemm::kBlock;
  using device::mxfp8_small_m_gemm::kWRows;
  constexpr uint32_t kK = nd::kK;
  constexpr uint32_t kKTiles = nd::kKTiles;

  auto M = SymbolicSize{"num_tokens"};
  auto N = SymbolicSize{"num_out"};
  auto ld_x = SymbolicSize{"x_stride"};
  auto ld_out = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, int64_t(kK)}).with_strides({ld_x, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({int64_t(kK)}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(gamma);
  TensorMatcher({N, int64_t(kK)}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w);
  TensorMatcher({M, N}).with_strides({ld_out, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w_scale);

  const int64_t m = M.unwrap(), n = N.unwrap();
  CHECK_HOST(m >= 1 && m <= kTok && n >= 1);
  CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (ld_x.unwrap() * 2) % 16 == 0)
      << "x rows must be 16-byte aligned";
  const uint32_t num_n_tiles = static_cast<uint32_t>(div_ceil(n, int64_t{kWRows}));
  CHECK_HOST(static_cast<int64_t>(w_scale.size(0)) >= int64_t(num_n_tiles) * kKTiles * kAtomBytes);
  const DLDevice dev = device.unwrap();

  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto w_map = tma::make_map(
      w.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {uint64_t(kK), static_cast<uint64_t>(n)},
      {uint64_t(kK)},
      {kBlock, kWRows},
      sw128);
  const nd::Params params{
      .w_sf = static_cast<const uint8_t*>(w_scale.data_ptr()),
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .gamma = static_cast<const bf16_t*>(gamma.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .x_stride = static_cast<uint32_t>(ld_x.unwrap()),
      .out_stride = static_cast<uint32_t>(ld_out.unwrap()),
      .num_tokens = static_cast<uint32_t>(m),
      .num_out = static_cast<uint32_t>(n),
      .eps = static_cast<float>(eps),
  };

  constexpr auto kKernel = nd::mxfp8_small_m_gemm_rmsnorm_kernel<kTok, kStages, kSplitK, kUsePDL>;
  constexpr uint32_t kSmem = sizeof(nd::Smem<kTok, kStages>) + 1024;
  runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmem);
  if constexpr (kSplitK > 1) {
    LaunchKernel(dim3{kSplitK, num_n_tiles}, nd::kNdThreads<kTok>, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kSplitK}})(kKernel, w_map, params);
  } else {
    LaunchKernel(dim3{1u, num_n_tiles}, nd::kNdThreads<kTok>, dev, kSmem).config({.use_pdl = kUsePDL})(kKernel, w_map, params);
  }
}

}  // namespace sglang
