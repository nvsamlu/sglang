// GLM-5.4 DEP (attention TP1, 64 heads) decode front, q half, in one launch (depk-3, R3 "fused attention front").
//
// Replaces, per attention slot, the stock chain after qkv_a:
//   fused_dual_rmsnorm_mxfp8_g32 (q_a RMSNorm -> MXFP8 g32; kv_a RMSNorm -> bf16),
//   q_b_proj (MXFP8 GEMM, 16384 x 2048),
//   W_UK absorb (bf16 bmm: q_nope [rows, 64, 192] x w_kc [64, 192, 512]),
//   set_mla_kv_concat_q_fp8 (MRoPE of q_pe / k_pe, e4m3 q [rows, 64, 576], e4m3 KV row write at loc).
//
// Grid: 64 clusters of 2 CTAs (one per head h) + one cluster of 2 KV CTAs.
//   CTA c of head h streams q_b tile 2h + c (q features h*256 + c*128 ..) and the W_UK rows of latent columns
//   c*256 .. c*256 + 255 of head h through one TMA ring (16 q_b k-blocks of 16 KB + 512 B scales, then 6 W_UK
//   atoms of 128 latent rows x 64 K bf16). The ring is issued with no PDL wait (weights depend on nothing upstream).
//   Warps 0-7, after griddepcontrol.wait: q_a RMSNorm -> MXFP8 into the SMEM B operand of every k-block (the thread
//   map, op order and scale rule of dual_rmsnorm_mxfp8_g32: same bytes); warp 9 runs the 16 block-scaled MMAs
//   (swap-AB: weights are A, M = 128; rows are N = kTok); warps 0-7 round the q_b tile to bf16 (as stock's GEMM
//   output) and either write it as the bf16 W_UK B operand (q_nope features: CTA 0 holds nope 0-127 = K atoms 0-1,
//   CTA 1 holds nope 128-191 = atom 2; each bulk-copies its atoms into the peer's SMEM over DSMEM) or, for q_pe
//   (CTA 1 features 64-127), apply the MRoPE pair rotation and store e4m3 q[:, h, 512:576]; warp 9 then runs the
//   W_UK MMAs (kind::f16, fp32 accumulate) and warps 0-7 store bf16 -> e4m3 q[:, h, c*256 ..].
//   KV CTAs: one warp per row, kv_a RMSNorm (dual_rmsnorm's k-path map and op order), e4m3, k_pe MRoPE, 576-B row
//   stored at kv + loc * kv_stride unless loc == skip_loc.
// Numerics: every elementwise step is the stock op order (bit-identical); the GEMMs accumulate in fp32 in a
// different order than flashinfer's q_b / cuBLAS's bmm (Q2).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

namespace sglang {

namespace device::glm54_front_qb {

using tcgen05 = ptx::TCGen05<1>;
using Desc = ptx::TCGen05Common;

inline constexpr uint32_t kHeads = 64;
inline constexpr uint32_t kQa = 2048;  // q_lora_rank
inline constexpr uint32_t kKv = 512;   // kv_lora_rank
inline constexpr uint32_t kRope = 64;
inline constexpr uint32_t kNope = 192;
inline constexpr uint32_t kQbOut = kHeads * (kNope + kRope);  // 16384
inline constexpr uint32_t kQbKT = kQa / 128;                    // 16 k-blocks
inline constexpr uint32_t kUkUnits = 6;                         // 2 latent tiles x 3 K atoms of 64
inline constexpr uint32_t kUnits = kQbKT + kUkUnits;
inline constexpr uint32_t kQRow = kKv + kRope;  // 576
inline constexpr uint32_t kTileBytes = 128 * 128;
inline constexpr uint32_t kAtomBytes = 512;
inline constexpr uint32_t kQCtas = 2 * kHeads;
inline constexpr uint32_t kKvCtas = 2;
inline constexpr uint32_t kThreads = 320;
inline constexpr uint32_t kEpiThreads = 256;
enum Warp : uint32_t { WARP_TMA = 8, WARP_MMA = 9 };
inline constexpr uint32_t kProbeStride = 24;
// Fused qkv_a (kFuseA): qkv [rows, 2624] = x [rows, 6144] (MXFP8) x W_qkv^T, split-K 6 ways over 21 tiles of 128
// output features: CTA i < 126 owns tile i / 6, k-blocks (i % 6) * 8 .. + 8, writes its fp32 partial and arrives on
// one counter. Once all 126 have arrived, CTA r < rows reduces row r: the 6 partials of each feature summed in split
// order (deterministic), bf16 (the GEMM's output rounding), then the stock q_a RMSNorm -> MXFP8 of that row (same op
// order: bit-identical to dual_rmsnorm on these bf16 values) into a global image already in the B operand's SMEM
// byte layout, and the row's KV entry. Every CTA then bulk-copies the image (q_b's B operand + scales).
inline constexpr uint32_t kXK = 6144;
inline constexpr uint32_t kQkvN = kQa + kKv + kRope;  // 2624
inline constexpr uint32_t kATiles = 21;
inline constexpr uint32_t kASplit = 6;
inline constexpr uint32_t kAKb = 8;          // k-blocks per split
inline constexpr uint32_t kAKT = kXK / 128;  // 48
inline constexpr uint32_t kAProducers = kATiles * kASplit;  // 126
// cnt[]: [0] split partials stored (126), [1] rows reduced (rows), [2] consumers (128; the last one resets all three)
inline constexpr uint32_t kCntPart = 0;
inline constexpr uint32_t kCntRows = 1;
inline constexpr uint32_t kCntCons = 2;

struct Params {
  const bf16_t* __restrict__ qkv;      // [rows, ld_qkv]: q_a [0, 2048) | kv_a [2048, 2560) | k_pe [2560, 2624)
  const bf16_t* __restrict__ gq;       // q_a_layernorm weight [2048]
  const bf16_t* __restrict__ gk;       // kv_a_layernorm weight [512]
  const uint8_t* __restrict__ wqb_sf;  // q_b UE8M0 scales, 128x4-swizzled atoms [128 tiles][16 k-blocks][512 B]
  const bf16_t* __restrict__ cos_sin;  // [positions, 64]: cos of pair j at j, sin at 32 + j
  const int64_t* __restrict__ positions;  // [3, pos_stride]
  const int64_t* __restrict__ loc;        // [rows]
  uint8_t* __restrict__ kv;               // [slots, kv_stride] e4m3 rows
  uint8_t* __restrict__ q_out;            // [rows, 64, 576] e4m3
  bf16_t* __restrict__ dbg_qb;            // optional [rows, 16384] q_b output (bf16); nullptr = off
  // kFuseA only: x scales (128x4 atoms [48 k-blocks][512 B]), W_qkv scales ([21 tiles][48][512 B]), qkv output
  // (bf16 [rows, >= 2048]: the normalized q_lora when write_qkv), split-K partials [21][6][kTok][128] fp32, the q_b B operand image
  // (MXFP8 [16 k-blocks][kTok rows][128 B] SW128) and its scales ([16][512 B] 128x4, bytes 4-15 of a row stay zero),
  // counters [3] int32 (zeroed once; self-resetting)
  const uint8_t* __restrict__ x_sf;
  const uint8_t* __restrict__ wqkv_sf;
  bf16_t* __restrict__ qkv_out;
  float* __restrict__ part;
  uint8_t* __restrict__ xq;
  uint8_t* __restrict__ xq_sf;
  int* __restrict__ cnt;
  uint32_t write_qkv;  // kFuseA: also write the normalized q_lora (bf16) into qkv_out[:, :2048] (DSA indexer layers)
  unsigned long long* __restrict__ probe;  // optional [ctas][kProbeStride] globaltimer stamps; nullptr = off
  uint64_t axis_bits;
  int64_t pos_stride;
  int64_t kv_stride;
  int64_t skip_loc;
  uint32_t ld_qkv;
  uint32_t num_rows;
  uint32_t pre_units;  // ring units the TMA warp issues before the q_a prologue has finished (>= kUnits: no gate)
  float eps_q;
  float eps_k;
};

SGL_DEVICE void probe_at(const Params& p, uint32_t ev) {
  if (p.probe != nullptr) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p.probe[blockIdx.x * kProbeStride + ev] = t;
  }
}

template <uint32_t N>
struct Ring {
  uint32_t stage = 0, phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1;
    }
  }
};

template <uint32_t kTok, uint32_t kStages>
struct Smem {
  alignas(1024) uint8_t w[kStages][kTileBytes];  // ring: q_b k-block (fp8) or W_UK atom (bf16), SW128 K-major
  // normalized q_a, MXFP8, SW128 K-major B operand: [8-row group][k-block][8 rows x 128 B] (group stride 16 KB =
  // the descriptor SBO), so each CTA's half of the rows (groups [c * G / 2, (c + 1) * G / 2)) is contiguous.
  alignas(1024) uint8_t xa[kTok / 8][kQbKT][1024];
  alignas(1024) uint8_t img[3][kTok * 128];      // q_nope bf16, the W_UK B operand per 64-K atom
  alignas(128) uint8_t sfa[kStages][kAtomBytes];
  alignas(128) uint8_t xsf[kQbKT][kAtomBytes];  // q_a scales, 128x4 layout (rows < 32 used)
  float part[kTok][2];
  alignas(8) uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t xa_full;
  uint64_t qb_full;
  uint64_t nope_bar;
  uint64_t uk_full;
  uint64_t pro_bar;  // q_a prologue done (local B operand written, peer copies issued): releases the gated ring
  uint64_t x_full;   // kFuseA: x k-blocks (in xa) + their scales (in xsf) landed
  uint64_t a_full;   // kFuseA: qkv_a MMAs done
  int bcast;
  uint32_t tmem_base;
};

SGL_DEVICE void tma_load_2d_evict_first(uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  constexpr uint64_t kEvictFirst = 0x12F0000000000000ULL;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3}], [%4], %5;" ::"r"(dst),
      "l"(tmap),
      "r"(c0),
      "r"(c1),
      "r"(ptx::to_shared(bar)),
      "l"(kEvictFirst)
      : "memory");
}

/// SMEM -> peer CTA SMEM bulk copy, completing `bytes` on the peer's mbarrier (both shared::cluster addresses).
SGL_DEVICE void bulk_s2cluster(uint32_t dst_cluster, const void* src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst_cluster),
      "r"(ptx::to_shared(src)),
      "r"(bytes),
      "r"(bar_cluster)
      : "memory");
}

template <bool kCluster>
SGL_DEVICE bool try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  if constexpr (kCluster) {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(done)
        : "r"(ptx::to_shared(bar)), "r"(parity)
        : "memory");
  } else {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(done)
        : "r"(ptx::to_shared(bar)), "r"(parity)
        : "memory");
  }
  return done != 0;
}

/// mbarrier parity wait with a watchdog: after ~2 s it prints the barrier code and traps (a hang becomes an error).
template <bool kCluster = false>
SGL_DEVICE void wait_bar(uint64_t* bar, uint32_t parity, uint32_t code) {
  if (try_wait<kCluster>(bar, parity)) return;
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (!try_wait<kCluster>(bar, parity)) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > 2000000000ull) {
      printf("glm54_front_qb watchdog: cta %d thread %d barrier %u parity %u\n", blockIdx.x, threadIdx.x, code, parity);
      __trap();
    }
  }
}

/// L2 (coherent) vector load: the fused qkv_a output is written by other CTAs of this grid.
template <typename V>
SGL_DEVICE void load_cg(V& v, const void* base, int64_t idx) {
  static_assert(sizeof(V) % 16 == 0);
  const uint4* src = reinterpret_cast<const uint4*>(base) + idx * int64_t(sizeof(V) / 16);
  uint4* dst = reinterpret_cast<uint4*>(&v);
#pragma unroll
  for (uint32_t i = 0; i < sizeof(V) / 16; ++i) dst[i] = __ldcg(src + i);
}

SGL_DEVICE int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE int ld_relaxed_gpu(const int* ptr) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

/// Spin (relaxed loads) until *ptr >= target, then one acquire fence; 2 s watchdog.
SGL_DEVICE void wait_ge(const int* ptr, int target, uint32_t code) {
  if (ld_relaxed_gpu(ptr) < target) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (ld_relaxed_gpu(ptr) < target) {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 > 2000000000ull) {
        printf("glm54_front watchdog: cta %d flag %u = %d < %d\n", blockIdx.x, code, ld_acquire_gpu(ptr), target);
        __trap();
      }
    }
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

/// Release-add (orders this thread's earlier writes, and those it observed through a CTA barrier, before the add).
SGL_DEVICE void red_release_gpu(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

/// dual_rmsnorm_mxfp8_g32's g32 quantization of one 16-element vector (the pair of lanes tid, tid ^ 1 holds a group of
/// 32): UE8M0 scale `sf` (0 when the group is all zero), e4m3 bytes `qw`.
SGL_DEVICE void quant_vec_mxfp8(AlignedVector<bf16x2_t, 8> out, uint32_t (&qw)[4], uint32_t& sf) {
  bf16x2_t amax2 = math::abs(out[0]);
#pragma unroll
  for (uint32_t j = 1; j < 8; ++j) amax2 = math::max(amax2, math::abs(out[j]));
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<2>(amax2));
  const float amax = math::max(amax2_f.x, amax2_f.y);
  const float normalized = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
  sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
  const float quant_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
#pragma unroll
  for (uint32_t j = 0; j < 8; j += 2) {
    const auto v0 = cast<fp32x2_t>(out[j]);
    const auto v1 = cast<fp32x2_t>(out[j + 1]);
    const uint16_t q0 =
        __nv_cvt_float2_to_fp8x2(make_float2(v0.x * quant_scale, v0.y * quant_scale), __NV_SATFINITE, __NV_E4M3);
    const uint16_t q1 =
        __nv_cvt_float2_to_fp8x2(make_float2(v1.x * quant_scale, v1.y * quant_scale), __NV_SATFINITE, __NV_E4M3);
    qw[j / 2] = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
  }
}

SGL_DEVICE uint16_t bf16x2_to_fp8x2(const bf16x2_t v) {
  const float2 f = __bfloat1622float2(v);
  return __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
}

SGL_DEVICE uint8_t bf16_to_fp8(const bf16_t v) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(__bfloat162float(v), __NV_SATFINITE, __NV_E4M3));
}

/// set_mla_kv_concat_q_fp8's rope_pair_to_fp8x2<kMrope = true>, bit for bit: pair x = (elem 2j, elem 2j + 1).
SGL_DEVICE void rope_coef(const Params& p, uint32_t row, uint32_t j, bf16_t& cs, bf16_t& sn) {
  const uint32_t axis = static_cast<uint32_t>(p.axis_bits >> (2 * j)) & 3u;
  const bf16_t* cache = p.cos_sin + p.positions[axis * p.pos_stride + row] * kRope;
  const bf16_t c = cache[j], s = cache[kRope / 2 + j], zero = __float2bfloat16(0.f);
  cs = __hadd(__hadd(axis == 0 ? c : zero, axis == 1 ? c : zero), axis == 2 ? c : zero);
  sn = __hadd(__hadd(axis == 0 ? s : zero, axis == 1 ? s : zero), axis == 2 ? s : zero);
}

SGL_DEVICE uint16_t rope_apply_fp8(bf16x2_t x, bf16_t cs, bf16_t sn) {
  return bf16x2_to_fp8x2(
      __halves2bfloat162(__hfma(cs, x.x, __hneg(__hmul_rn(sn, x.y))), __hfma(sn, x.x, __hmul_rn(cs, x.y))));
}

SGL_DEVICE uint16_t rope_pair_fp8(const Params& p, bf16x2_t x, uint32_t row, uint32_t j) {
  bf16_t cs, sn;
  rope_coef(p, row, j, cs, sn);
  return rope_apply_fp8(x, cs, sn);
}

/// One KV row (one warp): dual_rmsnorm_mxfp8_g32's k path (RMSNormTile<bf16, 512, 32 B, 32 threads, 1>: lane owns
/// elements 16 lane ..) and set_mla_kv_concat_q_fp8's KV role (k_pe pair `lane`, 576-B row at loc unless skip_loc).
SGL_DEVICE void kv_row_store(
    const Params& p, AlignedVector<bf16x2_t, 8> x, bf16x2_t pe, AlignedVector<bf16x2_t, 8> g, uint32_t row,
    uint32_t lane, bool pre = false, bf16_t cs = {}, bf16_t sn = {}, int64_t loc_pre = 0) {
  constexpr float kInvDim = 1.0f / static_cast<float>(kKv);
  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < 8; ++j) {
    const auto& e = unpack(x[j]);
    acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
    acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
  }
  const float sum = warp::reduce_sum<32>(acc0 + acc1);
  const float r = math::rsqrt(sum * kInvDim + p.eps_k);
  uint32_t q[4];
#pragma unroll
  for (uint32_t j = 0; j < 8; j += 2) {
    bf16x2_t o[2];
#pragma unroll
    for (uint32_t t = 0; t < 2; ++t) {
      const auto& e = unpack(x[j + t]);
      const auto& gg = unpack(g[j + t]);
      const fp32x2_t sc{math::fma_f32_bf16(e[0], gg[0], -0.0f) * r, math::fma_f32_bf16(e[1], gg[1], -0.0f) * r};
      o[t] = cast<bf16x2_t>(sc);
    }
    q[j / 2] = static_cast<uint32_t>(bf16x2_to_fp8x2(o[0])) | (static_cast<uint32_t>(bf16x2_to_fp8x2(o[1])) << 16);
  }
  const uint16_t rope = pre ? rope_apply_fp8(pe, cs, sn) : rope_pair_fp8(p, pe, row, lane);
  const int64_t loc = pre ? loc_pre : p.loc[row];
  if (loc != p.skip_loc) {
    uint8_t* dst = p.kv + loc * p.kv_stride;
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(q[0], q[1], q[2], q[3]);
    reinterpret_cast<uint16_t*>(dst + kKv)[lane] = rope;
  }
}

/// KV CTAs (unfused front): one warp per row.
template <bool kUsePDL>
SGL_DEVICE void kv_path(const Params& p, uint32_t gwarp, uint32_t nwarps, uint32_t lane) {
  using vec_t = AlignedVector<bf16x2_t, 8>;
  vec_t g;
  g.load(p.gk, lane);
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
  for (uint32_t row = gwarp; row < p.num_rows; row += nwarps) {
    const bf16_t* src = p.qkv + size_t(row) * p.ld_qkv + kQa;
    vec_t x;
    load_cg(x, src, lane);
    const uint32_t pe_bits = __ldcg(reinterpret_cast<const unsigned int*>(src + kKv) + lane);
    kv_row_store(p, x, *reinterpret_cast<const bf16x2_t*>(&pe_bits), g, row, lane);
  }
}

template <uint32_t kTok, uint32_t kStages, bool kUsePDL, bool kFuseA>
__global__ void __launch_bounds__(kThreads, 1) glm54_front_qb_kernel(
    const __grid_constant__ CUtensorMap wqb_map,
    const __grid_constant__ CUtensorMap wuk_map,
    const __grid_constant__ CUtensorMap wqkv_map,
    const __grid_constant__ CUtensorMap x_map,
    const Params p) {
  static_assert(kTok == 16 || kTok == 32);
  using S = Smem<kTok, kStages>;
  constexpr uint32_t kAccQb = 0;
  constexpr uint32_t kAccUk = kTok;
  constexpr uint32_t kSfBase = 3 * kTok;
  constexpr uint32_t kTmemCols = get_tmem_cols(kSfBase + 8u * kStages);
  constexpr uint32_t kHalf = kTok / 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane = get_lane_id();

  if (!kFuseA && blockIdx.x >= kQCtas) {
    // The KV cluster (unfused front only; the fused front's row reducers write the KV rows): no SMEM, no cluster
    // traffic.
    const uint32_t nwarps = kKvCtas * (kThreads / 32);
    kv_path<kUsePDL>(p, (blockIdx.x - kQCtas) * (kThreads / 32) + warp_id, nwarps, lane);
    return;
  }

  S& sm = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t h = blockIdx.x >> 1;
  const uint32_t c = blockIdx.x & 1u;  // == cluster rank (cluster dim 2)
  const uint32_t tile = 2u * h + c;
  const uint32_t tid = threadIdx.x;
  // kFuseA: CTAs < 126 also own qkv_a tile am, split as (8 k-blocks), ahead of q_b in the same ring.
  const bool producer = kFuseA && blockIdx.x < kAProducers;
  const uint32_t am = blockIdx.x / kASplit, as = blockIdx.x - kASplit * (blockIdx.x / kASplit);
  const uint32_t ua = producer ? kAKb : 0u;
  const uint32_t total = ua + kUnits;

  if (tid == 0) probe_at(p, 0);
  if (warp_id == WARP_MMA) {
    tcgen05::alloc(&sm.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == WARP_TMA && lane == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(&sm.full[s], 1);
      ptx::mbar_init(&sm.empty[s], 1);
    }
    ptx::mbar_init(&sm.xa_full, kFuseA ? 1 : 2);
    ptx::mbar_init(&sm.qb_full, 1);
    ptx::mbar_init(&sm.uk_full, 1);
    ptx::mbar_init(&sm.pro_bar, 1);
    ptx::mbar_init(&sm.x_full, 1);
    ptx::mbar_init(&sm.a_full, 1);
    // nope_bar: this arrival (expecting the peer's atoms) + the local image's arrival.
    ptx::mbar_init(&sm.nope_bar, 2);
    ptx::fence_barrier_init();
    ptx::mbar_arrive_expect_tx(&sm.nope_bar, (c == 0 ? 1u : 2u) * kTok * 128u);
    // xa_full (unfused): the peer's half of the rows (16 KB per 8-row group) + its scale bytes (16 k-blocks x rows
    // x 16 B); fused: the image copy's arrival carries all of it.
    if constexpr (!kFuseA) {
      ptx::mbar_arrive_expect_tx(&sm.xa_full, (kTok / 2) * kQbKT * 128u + kQbKT * (kTok / 2) * 16u);
    }
    ptx::prefetch_tensormap(&wqb_map);
    ptx::prefetch_tensormap(&wuk_map);
    if (producer) {
      ptx::prefetch_tensormap(&wqkv_map);
      ptx::prefetch_tensormap(&x_map);
    }
  } else if (warp_id < 8) {
    // Zero the q_a scale atoms (rows >= kTok and bytes 4-15 of each row stay zero).
    uint4* z = reinterpret_cast<uint4*>(&sm.xsf[0][0]);
    for (uint32_t i = tid; i < kQbKT * kAtomBytes / 16; i += kEpiThreads) z[i] = make_uint4(0, 0, 0, 0);
    ptx::fence_proxy_async_shared();  // before the peer's bulk copy rewrites its half of these bytes
  }
  __syncthreads();
  // Both CTAs' barriers are initialized before either bulk-copies into the other (overlaps the predecessor).
  ptx::bar_cluster_arrive_relaxed();
  ptx::bar_cluster_wait_acquire();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem = sm.tmem_base;

  if (warp_id == WARP_TMA) {
    // Weight ring: no PDL wait, the weights depend on nothing upstream.
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      for (uint32_t uu = 0; uu < total; ++uu) {
        if (producer && uu == ua) {
          // x (the input norm's MXFP8 output) after the PDL wait: this split's 8 k-blocks into xa (kTok rows x 128 B
          // each, SW128), their scale atoms into xsf.
          PDLWaitPrimary<kUsePDL>();
          ptx::mbar_arrive_expect_tx(&sm.x_full, kAKb * kTok * 128u + kAKb * kAtomBytes);
          for (uint32_t kb = 0; kb < kAKb; ++kb) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(&sm.xa[0][0][0]) + kb * kTok * 128u, &x_map,
                static_cast<int32_t>((as * kAKb + kb) * 128u), 0, &sm.x_full);
          }
          ptx::cp_async_bulk_g2s(
              &sm.xsf[0][0], p.x_sf + size_t(as * kAKb) * kAtomBytes, kAKb * kAtomBytes, &sm.x_full);
        }
        uint64_t* bar = &sm.full[ring.stage];
        if (uu == p.pre_units + ua) wait_bar(&sm.pro_bar, 0, 7);
        if (uu >= kStages) wait_bar(&sm.empty[ring.stage], ring.phase ^ 1, 1);
        const uint32_t u = uu - ua;  // q_b / W_UK unit (wraps for the qkv_a units, unused there)
        if (uu < ua) {
          ptx::mbar_arrive_expect_tx(bar, kTileBytes + kAtomBytes);
          tma_load_2d_evict_first(
              ptx::to_shared(sm.w[ring.stage]), &wqkv_map, static_cast<int32_t>((as * kAKb + uu) * 128u),
              static_cast<int32_t>(am * 128u), bar);
          ptx::cp_async_bulk_g2s(
              sm.sfa[ring.stage], p.wqkv_sf + (size_t(am) * kAKT + as * kAKb + uu) * kAtomBytes, kAtomBytes, bar);
        } else if (u < kQbKT) {
          ptx::mbar_arrive_expect_tx(bar, kTileBytes + kAtomBytes);
          tma_load_2d_evict_first(
              ptx::to_shared(sm.w[ring.stage]), &wqb_map, static_cast<int32_t>(u * 128u),
              static_cast<int32_t>(tile * 128u), bar);
          ptx::cp_async_bulk_g2s(
              sm.sfa[ring.stage], p.wqb_sf + (size_t(tile) * kQbKT + u) * kAtomBytes, kAtomBytes, bar);
        } else {
          const uint32_t v = u - kQbKT;
          const uint32_t mt = v / 3u, ka = v - 3u * (v / 3u);
          ptx::mbar_arrive_expect_tx(bar, kTileBytes);
          tma_load_2d_evict_first(
              ptx::to_shared(sm.w[ring.stage]), &wuk_map, static_cast<int32_t>(ka * 64u),
              static_cast<int32_t>(h * kKv + c * 256u + mt * 128u), bar);
        }
        if (uu == 0) probe_at(p, 1);
        if (uu == total - 1) probe_at(p, 15);
        ring.advance();
      }
    }
  } else if (warp_id == WARP_MMA) {
    Ring<kStages> ring;
    const auto idq = Desc::make_instr_desc_mxf8<128, kTok>();
    const auto idu = Desc::make_instr_desc_bf16<128, kTok>();
    if (producer) {
      // qkv_a split: 8 block-scaled MMAs (weights A, x rows B) into the q_b accumulator's columns.
      wait_bar(&sm.x_full, 0, 9);
      tcgen05::fence_after_thread_sync();
      if (lane == 0) probe_at(p, 16);
      for (uint32_t u = 0; u < kAKb; ++u) {
        wait_bar(&sm.full[ring.stage], ring.phase, 4);
        tcgen05::fence_after_thread_sync();
        if (warp::elect_one_lane()) {
          const auto a0 = Desc::make_desc_kmajor_sw128(sm.w[ring.stage]);
          const uint32_t sf_a = tmem + kSfBase + ring.stage * 8u;
          const uint32_t sf_b = sf_a + 4u;
          tcgen05::cp_32x128b_warpx4(sf_a, Desc::make_desc_sf_chunk(sm.sfa[ring.stage]).bits);
          tcgen05::cp_32x128b_warpx4(sf_b, Desc::make_desc_sf_chunk(sm.xsf[u]).bits);
          const auto b0 = Desc::make_desc_kmajor_sw128(&sm.xa[0][0][0] + u * kTok * 128u);
#pragma unroll
          for (uint32_t kk = 0; kk < 4; ++kk) {
            tcgen05::mma_mxf8_ss(
                tmem + kAccQb, a0.advance_bytes(kk * 32u).bits, b0.advance_bytes(kk * 32u).bits,
                idq.with_sf_id(kk).bits, sf_a, sf_b, (u == 0 && kk == 0) ? 0u : 1u);
          }
          tcgen05::commit(&sm.empty[ring.stage]);
          if (u == kAKb - 1) tcgen05::commit(&sm.a_full);
        }
        __syncwarp();
        ring.advance();
      }
    }
    wait_bar<true>(&sm.xa_full, 0, 2);
    tcgen05::fence_after_thread_sync();
    if (lane == 0) probe_at(p, 10);
    for (uint32_t u = 0; u < kUnits; ++u) {
      if (u == kQbKT) {
        wait_bar<true>(&sm.nope_bar, 0, 3);
        tcgen05::fence_after_thread_sync();
        if (lane == 0) probe_at(p, 6);
      }
      wait_bar(&sm.full[ring.stage], ring.phase, 4);
      tcgen05::fence_after_thread_sync();
      if (warp::elect_one_lane()) {
        const auto a0 = Desc::make_desc_kmajor_sw128(sm.w[ring.stage]);
        if (u < kQbKT) {
          const uint32_t sf_a = tmem + kSfBase + ring.stage * 8u;
          const uint32_t sf_b = sf_a + 4u;
          tcgen05::cp_32x128b_warpx4(sf_a, Desc::make_desc_sf_chunk(sm.sfa[ring.stage]).bits);
          tcgen05::cp_32x128b_warpx4(sf_b, Desc::make_desc_sf_chunk(sm.xsf[u]).bits);
          // fused: [k-block][kTok rows][128 B] (the image's layout); unfused: [8-row group][k-block][1024 B]
          const auto b0 = kFuseA ? Desc::make_desc_kmajor_sw128(&sm.xa[0][0][0] + u * kTok * 128u)
                                 : Desc::make_smem_desc(2, &sm.xa[0][u][0], kQbKT * 1024u);
#pragma unroll
          for (uint32_t kk = 0; kk < 4; ++kk) {
            tcgen05::mma_mxf8_ss(
                tmem + kAccQb, a0.advance_bytes(kk * 32u).bits, b0.advance_bytes(kk * 32u).bits,
                idq.with_sf_id(kk).bits, sf_a, sf_b, (u == 0 && kk == 0) ? 0u : 1u);
          }
        } else {
          const uint32_t v = u - kQbKT;
          const uint32_t mt = v / 3u, ka = v - 3u * (v / 3u);
          const auto b0 = Desc::make_desc_kmajor_sw128(sm.img[ka]);
#pragma unroll
          for (uint32_t kk = 0; kk < 4; ++kk) {
            tcgen05::mma_f16_ss(
                tmem + kAccUk + mt * kTok, a0.advance_bytes(kk * 32u).bits, b0.advance_bytes(kk * 32u).bits,
                idu.bits, (ka == 0 && kk == 0) ? 0u : 1u);
          }
        }
        if (u + kStages < kUnits) tcgen05::commit(&sm.empty[ring.stage]);
        if (u == kQbKT - 1) tcgen05::commit(&sm.qb_full);
        if (u == kUnits - 1) tcgen05::commit(&sm.uk_full);
      }
      __syncwarp();
      ring.advance();
    }
  } else {
    if constexpr (kFuseA) {
      // ---- warps 0-7 (kFuseA): this split's qkv_a partial; CTAs < rows reduce one row each into the q_b operand
      // image (q_a RMSNorm -> MXFP8 in dual_rmsnorm_mxfp8_g32's op order and scale rule, already in the SMEM byte
      // layout); then every CTA bulk-copies the image into its B operand; the reducers write their row's KV entry
      // after their signal (off the critical path).
      using vec_t = AlignedVector<bf16x2_t, 8>;
      constexpr float kInvDim = 1.0f / static_cast<float>(kQa);
      const bool reducer = blockIdx.x < p.num_rows;
      vec_t gv, kv_g;  // q_a gamma, vector tid (reducer threads < 128); kv_a gamma, vector lane (reducer warp 2)
      if (reducer && tid < 128u) gv.load(p.gq, tid);
      if (reducer && warp_id == 2u) kv_g.load(p.gk, lane);
      PDLWaitPrimary<kUsePDL>();
      // reducer warp 2: the row's k_pe rotation coefficients and KV slot, ahead of the flag wait
      bf16_t kv_cs{}, kv_sn{};
      int64_t kv_loc = 0;
      if (reducer && warp_id == 2u) {
        rope_coef(p, blockIdx.x, lane, kv_cs, kv_sn);
        kv_loc = p.loc[blockIdx.x];
      }
      if (producer) {
        const uint32_t q4 = warp_id & 3u, hf = warp_id >> 2;
        wait_bar(&sm.a_full, 0, 10);
        tcgen05::fence_after_thread_sync();
        float acc[kHalf];
        tcgen05::ld_32x32b<kHalf>(tmem + kAccQb + hf * kHalf + ((q4 * 32u) << 16), acc);
        tcgen05::wait_ld();
        const uint32_t f = q4 * 32u + lane;
        float* dst = p.part + size_t(blockIdx.x) * kTok * 128u;
#pragma unroll
        for (uint32_t jj = 0; jj < kHalf; ++jj) {
          const uint32_t row = hf * kHalf + jj;
          if (row < p.num_rows) __stcg(dst + row * 128u + f, acc[jj]);
        }
        tcgen05::fence_before_thread_sync();
        ptx::bar_sync(1, kEpiThreads);
        if (tid == 0) {
          probe_at(p, 17);
          red_release_gpu(p.cnt + kCntPart, 1);
        }
      }
      // the reducer's KV inputs (registers: the SMEM row is rewritten later by the peer's copies)
      vec_t kv_x;
      bf16x2_t kv_pe{};
      if (reducer) {
        const uint32_t row = blockIdx.x;
        bf16_t* rowbuf = reinterpret_cast<bf16_t*>(&sm.img[0][0]);  // [2624] bf16; img is free until q_b is done
        if (tid == 0) {
          wait_ge(p.cnt + kCntPart, int(kAProducers), 11);
          probe_at(p, 20);
        }
        ptx::bar_sync(1, kEpiThreads);
        // the row's 6 partials of every tile, summed in split order (deterministic), rounded to bf16 (GEMM output)
        constexpr uint32_t kQ4 = kQkvN / 4u;  // 656 groups of 4 features
        constexpr uint32_t kIt = (kQ4 + kEpiThreads - 1) / kEpiThreads;
        float4 v[kIt][kASplit];
#pragma unroll
        for (uint32_t it = 0; it < kIt; ++it) {
          const uint32_t q = tid + it * kEpiThreads;
          const uint32_t t = q / 32u, f4 = q % 32u;
#pragma unroll
          for (uint32_t sp = 0; sp < kASplit; ++sp) {
            v[it][sp] = q < kQ4 ? __ldcg(reinterpret_cast<const float4*>(
                                      p.part + (size_t(t * kASplit + sp) * kTok + row) * 128u) + f4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
#pragma unroll
        for (uint32_t it = 0; it < kIt; ++it) {
          const uint32_t q = tid + it * kEpiThreads;
          if (q < kQ4) {
            float4 s = v[it][0];
#pragma unroll
            for (uint32_t sp = 1; sp < kASplit; ++sp) {
              s.x += v[it][sp].x;
              s.y += v[it][sp].y;
              s.z += v[it][sp].z;
              s.w += v[it][sp].w;
            }
            bf16_t b[4] = {cast<bf16_t, fp32_t>(s.x), cast<bf16_t, fp32_t>(s.y), cast<bf16_t, fp32_t>(s.z),
                           cast<bf16_t, fp32_t>(s.w)};
            uint2 packed;
            __builtin_memcpy(&packed, b, sizeof(packed));
            *reinterpret_cast<uint2*>(rowbuf + q * 4u) = packed;
          }
        }
        ptx::bar_sync(1, kEpiThreads);
        if (tid == 0) probe_at(p, 21);
        if (warp_id < 2u) {
          // q_a sum of squares in the q path's order: thread t64 = tid owns vectors t64 and 64 + t64, two fma chains,
          // warp tree, then warp 0 + warp 1.
          const vec_t* rv = reinterpret_cast<const vec_t*>(rowbuf);
          vec_t x0 = rv[tid], x1 = rv[64u + tid];
          float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const auto& e = unpack(x0[j]);
            acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
            acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
          }
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const auto& e = unpack(x1[j]);
            acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
            acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
          }
          const float s = warp::reduce_sum<32>(acc0 + acc1);
          if (lane == 0) sm.part[0][warp_id] = s;
        } else if (warp_id == 2u) {
          kv_x = reinterpret_cast<const vec_t*>(rowbuf + kQa)[lane];
          kv_pe = reinterpret_cast<const bf16x2_t*>(rowbuf + kQa + kKv)[lane];
        }
        ptx::bar_sync(1, kEpiThreads);
        if (tid < 128u) {
          float sum = 0.0f;
          sum += sm.part[0][0];
          sum += sm.part[0][1];
          const float r = math::rsqrt(sum * kInvDim + p.eps_q);
          vec_t x = reinterpret_cast<const vec_t*>(rowbuf)[tid];
          vec_t out;
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const auto& e = unpack(x[j]);
            const auto& gg = unpack(gv[j]);
            const fp32x2_t sc{math::fma_f32_bf16(e[0], gg[0], -0.0f) * r, math::fma_f32_bf16(e[1], gg[1], -0.0f) * r};
            out[j] = cast<bf16x2_t>(sc);
          }
          if (p.write_qkv != 0u) {
            // the q path's bf16 output (dual_rmsnorm_mxfp8_g32's q_out), for layers whose DSA indexer runs
            uint4* dq = reinterpret_cast<uint4*>(p.qkv_out + size_t(row) * p.ld_qkv) + tid * 2u;
            const uint4* sq = reinterpret_cast<const uint4*>(&out);
            dq[0] = sq[0];
            dq[1] = sq[1];
          }
          uint32_t qw[4], sf;
          quant_vec_mxfp8(out, qw, sf);
          const uint32_t kb = tid / 8u, ch = tid % 8u;
          *reinterpret_cast<uint4*>(p.xq + kb * kTok * 128u + (row >> 3) * 1024u + Desc::sw128_off(row & 7u, ch)) =
              make_uint4(qw[0], qw[1], qw[2], qw[3]);
          if ((tid & 1u) == 0u) p.xq_sf[kb * kAtomBytes + row * 16u + (tid / 2u) % 4u] = static_cast<uint8_t>(sf);
          fence_proxy_async_global();  // the image is read by other CTAs' bulk copies
        }
        ptx::fence_proxy_async_shared();  // rowbuf (img) is rewritten later by async copies
        ptx::bar_sync(1, kEpiThreads);
        if (tid == 0) {
          red_release_gpu(p.cnt + kCntRows, 1);
          probe_at(p, 18);
        }
      }
      if (tid == 0) {
        wait_ge(p.cnt + kCntRows, int(p.num_rows), 12);
        probe_at(p, 19);
        fence_proxy_async_global();
        const uint32_t r8 = (p.num_rows + 7u) & ~7u;
        ptx::mbar_arrive_expect_tx(&sm.xa_full, kQbKT * r8 * 128u + kQbKT * kAtomBytes);
        for (uint32_t kb = 0; kb < kQbKT; ++kb) {
          ptx::cp_async_bulk_g2s(&sm.xa[0][0][0] + kb * kTok * 128u, p.xq + kb * kTok * 128u, r8 * 128u, &sm.xa_full);
        }
        ptx::cp_async_bulk_g2s(&sm.xsf[0][0], p.xq_sf, kQbKT * kAtomBytes, &sm.xa_full);
        ptx::mbar_arrive(&sm.pro_bar);
        probe_at(p, 3);
        // consumer count (the last one resets the three counters), after the copies are on their way
        const int old = atomicAdd(p.cnt + kCntCons, 1);
        if (old == int(kQCtas) - 1) {
          p.cnt[kCntPart] = 0;
          p.cnt[kCntRows] = 0;
          p.cnt[kCntCons] = 0;
        }
      }
      if (reducer && warp_id == 2u) kv_row_store(p, kv_x, kv_pe, kv_g, blockIdx.x, lane, true, kv_cs, kv_sn, kv_loc);
      PDLTriggerSecondary<kUsePDL>();
    } else {
      // ---- warps 0-7: q_a RMSNorm -> MXFP8 B operand (dual_rmsnorm_mxfp8_g32's q path, TileQ =
      // RMSNormTile<bf16, 2048, 32 B, 64 threads, 1>: thread t64 of a row owns vectors t64 and 64 + t64 of 16 elements).
      using vec_t = AlignedVector<bf16x2_t, 8>;
      constexpr uint32_t kHalfRows = kTok / 2;  // rows this CTA normalizes: [c * kHalfRows, (c + 1) * kHalfRows)
      constexpr uint32_t kRpg = kHalfRows / 4;  // rows per 64-thread group
      constexpr float kInvDim = 1.0f / static_cast<float>(kQa);
      const uint32_t grp = tid / 64u, t64 = tid % 64u, wig = t64 / 32u;
      vec_t g[2];
      g[0].load(p.gq, t64);
      g[1].load(p.gq, 64u + t64);
      PDLWaitPrimary<kUsePDL>();
      PDLTriggerSecondary<kUsePDL>();
      if (tid == 0) probe_at(p, 2);
      vec_t x[kRpg][2];
#pragma unroll
      for (uint32_t rr = 0; rr < kRpg; ++rr) {
        const uint32_t row = c * kHalfRows + grp + 4u * rr;
        if (row < p.num_rows) {
          const bf16_t* src = p.qkv + size_t(row) * p.ld_qkv;
          load_cg(x[rr][0], src, t64);
          load_cg(x[rr][1], src, 64u + t64);
        } else {
          x[rr][0].fill(bf16x2_t{});
          x[rr][1].fill(bf16x2_t{});
        }
      }
#pragma unroll
      for (uint32_t rr = 0; rr < kRpg; ++rr) {
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const auto& e = unpack(x[rr][i][j]);
            acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
            acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
          }
        }
        const float s = warp::reduce_sum<32>(acc0 + acc1);
        if (lane == 0) sm.part[c * kHalfRows + grp + 4u * rr][wig] = s;
      }
      if (tid == 0) probe_at(p, 11);
      ptx::bar_sync(1, kEpiThreads);
      if (tid == 0) probe_at(p, 9);
#pragma unroll
      for (uint32_t rr = 0; rr < kRpg; ++rr) {
        const uint32_t row = c * kHalfRows + grp + 4u * rr;
        float sum = 0.0f;
        sum += sm.part[row][0];
        sum += sm.part[row][1];
        const float r = math::rsqrt(sum * kInvDim + p.eps_q);
        const bool valid = row < p.num_rows;
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
          vec_t out;
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const auto& e = unpack(x[rr][i][j]);
            const auto& gg = unpack(g[i][j]);
            const fp32x2_t sc{math::fma_f32_bf16(e[0], gg[0], -0.0f) * r, math::fma_f32_bf16(e[1], gg[1], -0.0f) * r};
            out[j] = cast<bf16x2_t>(sc);
          }
          uint32_t qw[4], sf;
          quant_vec_mxfp8(out, qw, sf);
          if (!valid) {
            qw[0] = qw[1] = qw[2] = qw[3] = 0u;
            sf = 0u;
          }
          const uint32_t vec = i * 64u + t64;  // 16-element vector index; k-block vec / 8, 16-B chunk vec % 8
          *reinterpret_cast<uint4*>(&sm.xa[row >> 3][vec / 8u][Desc::sw128_off(row & 7u, vec % 8u)]) =
              make_uint4(qw[0], qw[1], qw[2], qw[3]);
          if ((t64 & 1u) == 0u) sm.xsf[vec / 8u][row * 16u + (vec / 2u) % 4u] = static_cast<uint8_t>(sf);
        }
      }
      if (tid == 0) probe_at(p, 12);
      ptx::fence_proxy_async_shared();
      ptx::bar_sync(1, kEpiThreads);
      if (warp_id == 0) {
        if (lane == 0) probe_at(p, 13);
        // This CTA's rows to the peer: one bulk copy of its 8-row groups, one per k-block of its scale bytes.
        const uint32_t peer = c ^ 1u;
        const uint32_t bar = ptx::mapa_shared(&sm.xa_full, peer);
        if (lane == 0) {
          uint8_t* src = &sm.xa[c * (kTok / 16)][0][0];
          bulk_s2cluster(ptx::mapa_shared(src, peer), src, (kTok / 16) * kQbKT * 1024u, bar);
        }
        if (lane < kQbKT) {
          uint8_t* src = &sm.xsf[lane][c * kHalfRows * 16u];
          bulk_s2cluster(ptx::mapa_shared(src, peer), src, kHalfRows * 16u, bar);
        }
        if (lane == 0) probe_at(p, 14);
        __syncwarp();
        if (lane == 0) {
          ptx::mbar_arrive(&sm.xa_full);
          ptx::mbar_arrive(&sm.pro_bar);
          probe_at(p, 3);
        }
      }

    }

    // ---- q_b tile: bf16 rounding (stock GEMM output), then q_nope -> W_UK B operand / q_pe -> MRoPE -> e4m3.
    const uint32_t q4 = warp_id & 3u, hf = warp_id >> 2;
    const uint32_t f = c * 128u + q4 * 32u + lane;  // q feature within head h (0..255)
    const bool is_pe = f >= kNope;
    // q_pe lanes: their rows' cos / sin (static cache, positions after the wait above) ahead of the MMAs.
    bf16_t cs_r[kHalf], sn_r[kHalf];
    if (is_pe) {
      const uint32_t jp = (f - kNope) / 2u;
      const uint32_t axis = static_cast<uint32_t>(p.axis_bits >> (2 * jp)) & 3u;
      const bf16_t zero = __float2bfloat16(0.f);
#pragma unroll
      for (uint32_t jj = 0; jj < kHalf; ++jj) {
        const uint32_t row = hf * kHalf + jj;
        const int64_t pos = row < p.num_rows ? p.positions[axis * p.pos_stride + row] : 0;
        const bf16_t* cache = p.cos_sin + pos * kRope;
        const bf16_t cv = cache[jp], sv = cache[kRope / 2 + jp];
        cs_r[jj] = __hadd(__hadd(axis == 0 ? cv : zero, axis == 1 ? cv : zero), axis == 2 ? cv : zero);
        sn_r[jj] = __hadd(__hadd(axis == 0 ? sv : zero, axis == 1 ? sv : zero), axis == 2 ? sv : zero);
      }
    }
    wait_bar(&sm.qb_full, 0, 5);
    tcgen05::fence_after_thread_sync();
    if (tid == 0) probe_at(p, 4);
    float acc[kHalf];
    tcgen05::ld_32x32b<kHalf>(tmem + kAccQb + hf * kHalf + ((q4 * 32u) << 16), acc);
    tcgen05::wait_ld();
    const size_t q_row_stride = size_t(kHeads) * kQRow;
#pragma unroll
    for (uint32_t jj = 0; jj < kHalf; ++jj) {
      const uint32_t row = hf * kHalf + jj;
      const bf16_t v = cast<bf16_t, fp32_t>(acc[jj]);
      if (p.dbg_qb != nullptr && row < p.num_rows) p.dbg_qb[size_t(row) * kQbOut + h * 256u + f] = v;
      if (!is_pe) {
        const uint32_t col = f % 64u;
        *reinterpret_cast<bf16_t*>(&sm.img[f / 64u][Desc::sw128_off(row, col / 8u) + (col % 8u) * 2u]) = v;
      } else {
        const bf16_t partner = __shfl_xor_sync(warp::kFullMask, v, 1);
        if ((lane & 1u) == 0u && row < p.num_rows) {
          const bf16_t cs = cs_r[jj], sn = sn_r[jj];
          const uint16_t o = bf16x2_to_fp8x2(
              __halves2bfloat162(__hfma(cs, v, __hneg(__hmul_rn(sn, partner))), __hfma(sn, v, __hmul_rn(cs, partner))));
          *reinterpret_cast<uint16_t*>(p.q_out + row * q_row_stride + h * kQRow + kKv + (f - kNope)) = o;
        }
      }
    }
    ptx::fence_proxy_async_shared();
    ptx::bar_sync(1, kEpiThreads);
    if (tid == 0) {
      // This CTA's atoms to the peer (CTA 0: atoms 0-1, CTA 1: atom 2), then the local arrival.
      const uint32_t a_lo = c == 0 ? 0u : 2u;
      const uint32_t nbytes = (c == 0 ? 2u : 1u) * kTok * 128u;
      bulk_s2cluster(ptx::mapa_shared(&sm.img[a_lo][0], c ^ 1u), &sm.img[a_lo][0], nbytes,
                     ptx::mapa_shared(&sm.nope_bar, c ^ 1u));
      ptx::mbar_arrive(&sm.nope_bar);
      probe_at(p, 5);
    }

    // ---- W_UK: bf16 -> e4m3 q[:, h, c*256 ..] (stock: bmm bf16 output, then the e4m3 cast).
    wait_bar(&sm.uk_full, 0, 6);
    tcgen05::fence_after_thread_sync();
    if (tid == 0) probe_at(p, 7);
#pragma unroll
    for (uint32_t mt = 0; mt < 2; ++mt) {
      tcgen05::ld_32x32b<kHalf>(tmem + kAccUk + mt * kTok + hf * kHalf + ((q4 * 32u) << 16), acc);
      tcgen05::wait_ld();
      const uint32_t l = c * 256u + mt * 128u + q4 * 32u + lane;
#pragma unroll
      for (uint32_t jj = 0; jj < kHalf; ++jj) {
        const uint32_t row = hf * kHalf + jj;
        if (row < p.num_rows) p.q_out[row * q_row_stride + h * kQRow + l] = bf16_to_fp8(cast<bf16_t, fp32_t>(acc[jj]));
      }
    }
    tcgen05::fence_before_thread_sync();
    ptx::bar_sync(1, kEpiThreads);
    if (tid == 0) probe_at(p, 8);
  }

  // The peer's copy into this CTA has landed (uk_full implies nope_bar) and ours into it as well once it arrives
  // here: no CTA exits while a DSMEM copy from or into it can still be in flight.
  __syncwarp();
  ptx::bar_cluster_arrive_release<false>();
  ptx::bar_cluster_wait_acquire<false>();
  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem, kTmemCols);
  }
}


// ---- L2 prefetch of the front's weights (one launch ahead of the front's first kernel) ----
inline constexpr uint32_t kPfRegions = 6;
struct PfParams {
  const uint8_t* ptr[kPfRegions];
  uint64_t bytes[kPfRegions];  // multiples of 16
  uint32_t chunk;              // bytes per cp.async.bulk.prefetch (multiple of 16)
};

/// Triggers its dependents at entry (they launch and load their own constants), waits for its predecessor (so the
/// prefetch traffic starts no earlier than a front whose first kernel waits would, and its completion orders the
/// dependents after the predecessor), then each thread issues bulk L2 prefetches of chunks, region by region.
__global__ void front_l2_prefetch_kernel(const __grid_constant__ PfParams p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint64_t nthr = uint64_t(gridDim.x) * blockDim.x;
  uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t first = 0;  // global chunk index of the region's first chunk
#pragma unroll 1
  for (uint32_t r = 0; r < kPfRegions; ++r) {
    const uint64_t n = (p.bytes[r] + p.chunk - 1) / p.chunk;
#pragma unroll 1
    for (; g < first + n; g += nthr) {
      const uint64_t off = (g - first) * p.chunk;
      const uint64_t rem = p.bytes[r] - off;
      const uint32_t sz = static_cast<uint32_t>(rem < p.chunk ? rem : p.chunk);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.ptr[r] + off), "r"(sz) : "memory");
    }
    first += n;
  }
}

// ---- bench helpers (critical-path timing under PDL; not used by the engine) ----
/// Triggers its dependents at entry, spins `ns` nanoseconds, then block 0 stamps stamps[5].
__global__ void front_bench_spin_kernel(unsigned long long* stamps, unsigned long long ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  } while (t1 - t0 < ns);
  if (threadIdx.x == 0 && blockIdx.x == 0) stamps[5] = t1;
}

/// Plain launch (no PDL): runs after its predecessor completes; stamps stamps[6].
__global__ void front_bench_stamp_kernel(unsigned long long* stamps) {
  if (threadIdx.x == 0) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    stamps[6] = t;
  }
}

}  // namespace device::glm54_front_qb

template <uint32_t kTok, uint32_t kStages, bool kUsePDL>
void glm54_front_qb(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView gq,
    tvm::ffi::TensorView gk,
    tvm::ffi::TensorView wqb,
    tvm::ffi::TensorView wqb_sf,
    tvm::ffi::TensorView wuk,
    tvm::ffi::TensorView cos_sin,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView loc,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView dbg_qb,
    int64_t axis_bits,
    int64_t skip_loc,
    double eps_q,
    double eps_k,
    int64_t probe_ptr,
    int64_t pre_units,
    int64_t l2pf,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView x_sf,
    tvm::ffi::TensorView wqkv,
    tvm::ffi::TensorView wqkv_sf,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView cnt) {
  using namespace host;
  using namespace device::glm54_front_qb;
  // fused qkv_a when `x` is given (2-D): `qkv` is then the kernel's bf16 qkv_a output buffer
  const bool fuse = x.ndim() == 2;

  auto R = SymbolicSize{"num_rows"};
  auto ld_qkv = SymbolicSize{"ld_qkv"};
  auto pos_stride = SymbolicSize{"pos_stride"};
  auto kv_stride = SymbolicSize{"kv_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, int64_t{kQa + kKv + kRope}})
      .with_strides({ld_qkv, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(qkv);
  TensorMatcher({int64_t{kQa}}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(gq);
  TensorMatcher({int64_t{kKv}}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(gk);
  TensorMatcher({int64_t{kQbOut}, int64_t{kQa}}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(wqb);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(wqb_sf);
  TensorMatcher({int64_t{kHeads * kKv}, int64_t{kNope}}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(wuk);
  TensorMatcher({-1, int64_t{kRope}}).with_dtype<bf16_t>().with_device(device).verify(cos_sin);
  TensorMatcher({3, -1}).with_strides({pos_stride, 1}).with_dtype<int64_t>().with_device(device).verify(positions);
  TensorMatcher({R}).with_dtype<int64_t>().with_device(device).verify(loc);
  TensorMatcher({-1, int64_t{kQRow}}).with_strides({kv_stride, 1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(kv);
  TensorMatcher({R, int64_t{kHeads}, int64_t{kQRow}}).with_dtype<uint8_t>().with_device(device).verify(q_out);
  const int64_t rows = R.unwrap();
  CHECK_HOST(rows >= 1 && rows <= kTok) << "rows " << rows << " > kTok " << kTok;
  CHECK_HOST(static_cast<int64_t>(wqb_sf.size(0)) >= int64_t(kQbOut / 128) * kQbKT * kAtomBytes);
  CHECK_HOST(static_cast<int64_t>(positions.size(1)) >= rows);
  CHECK_HOST(kv_stride.unwrap() % 16 == 0);
  const bool dbg = dbg_qb.ndim() == 2;
  if (dbg) {
    TensorMatcher({R, int64_t{kQbOut}}).with_dtype<bf16_t>().with_device(device).verify(dbg_qb);
  }
  const DLDevice dev = device.unwrap();

  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto wqb_map = tma::make_map(
      wqb.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uint64_t{kQa}, uint64_t{kQbOut}}, {uint64_t{kQa}}, {128u, 128u},
      sw128);
  const auto wuk_map = tma::make_map(
      wuk.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {uint64_t{kNope}, uint64_t{kHeads * kKv}},
      {uint64_t{kNope * 2}}, {64u, 128u}, sw128);
  Params params{};
  params.qkv = static_cast<const bf16_t*>(qkv.data_ptr());
  params.gq = static_cast<const bf16_t*>(gq.data_ptr());
  params.gk = static_cast<const bf16_t*>(gk.data_ptr());
  params.wqb_sf = static_cast<const uint8_t*>(wqb_sf.data_ptr());
  params.cos_sin = static_cast<const bf16_t*>(cos_sin.data_ptr());
  params.positions = static_cast<const int64_t*>(positions.data_ptr());
  params.loc = static_cast<const int64_t*>(loc.data_ptr());
  params.kv = static_cast<uint8_t*>(kv.data_ptr());
  params.q_out = static_cast<uint8_t*>(q_out.data_ptr());
  params.dbg_qb = dbg ? static_cast<bf16_t*>(dbg_qb.data_ptr()) : nullptr;
  params.probe = reinterpret_cast<unsigned long long*>(probe_ptr);
  params.axis_bits = static_cast<uint64_t>(axis_bits);
  params.pos_stride = pos_stride.unwrap();
  params.kv_stride = kv_stride.unwrap();
  params.skip_loc = skip_loc;
  params.ld_qkv = static_cast<uint32_t>(ld_qkv.unwrap());
  params.num_rows = static_cast<uint32_t>(rows);
  params.pre_units = static_cast<uint32_t>(pre_units < 0 ? 0 : (pre_units > 1000 ? 1000 : pre_units));
  params.eps_q = static_cast<float>(eps_q);
  params.eps_k = static_cast<float>(eps_k);
  params.write_qkv = (l2pf & 4) ? 0u : 1u;  // opts: bit 2 = no q_lora output
  constexpr uint32_t kSmem = sizeof(Smem<kTok, kStages>) + 1024;
  if (fuse) {
    TensorMatcher({R, int64_t{kXK}}).with_strides({int64_t{kXK}, 1}).with_dtype<fp8_e4m3_t>().with_device(device)
        .ensure_alignment(16).verify(x);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(x_sf);
    TensorMatcher({int64_t{kQkvN}, int64_t{kXK}}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16)
        .verify(wqkv);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(wqkv_sf);
    TensorMatcher({-1}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(part);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(cnt);
    CHECK_HOST(static_cast<int64_t>(x_sf.size(0)) >= int64_t(128) * (kXK / 32)) << "x scales: 128x4 atoms, >= 128 rows";
    CHECK_HOST(static_cast<int64_t>(wqkv_sf.size(0)) >= int64_t(kATiles) * kAKT * kAtomBytes);
    CHECK_HOST(static_cast<int64_t>(part.size(0)) >= int64_t(kAProducers) * kTok * 128 + (kTok * kQa + kQbKT * kAtomBytes) / 4)
        << "workspace: partials + B operand image + scales (zero-initialized)";
    CHECK_HOST(static_cast<int64_t>(cnt.size(0)) >= 3);
    CHECK_HOST(ld_qkv.unwrap() % 8 == 0) << "q_lora output rows: 16-byte aligned";
    params.x_sf = static_cast<const uint8_t*>(x_sf.data_ptr());
    params.wqkv_sf = static_cast<const uint8_t*>(wqkv_sf.data_ptr());
    params.qkv_out = static_cast<bf16_t*>(qkv.data_ptr());
    params.part = static_cast<float*>(part.data_ptr());
    params.xq = reinterpret_cast<uint8_t*>(params.part + size_t(kAProducers) * kTok * 128);
    params.xq_sf = params.xq + size_t(kTok) * kQa;
    params.cnt = static_cast<int*>(cnt.data_ptr());
    const auto wqkv_map = tma::make_map(
        wqkv.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uint64_t{kXK}, uint64_t{kQkvN}}, {uint64_t{kXK}}, {128u, 128u},
        sw128);
    const auto x_map = tma::make_map(
        x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uint64_t{kXK}, static_cast<uint64_t>(rows)}, {uint64_t{kXK}},
        {128u, kTok}, sw128);
    constexpr auto kKernel = glm54_front_qb_kernel<kTok, kStages, kUsePDL, true>;
    runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmem);
    LaunchKernel(dim3{kQCtas}, kThreads, dev, kSmem).config({.use_pdl = kUsePDL, .cluster_dim = std::optional{dim3{2, 1, 1}}})(
        kKernel, wqb_map, wuk_map, wqkv_map, x_map, params);
  } else {
    constexpr auto kKernel = glm54_front_qb_kernel<kTok, kStages, kUsePDL, false>;
    runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmem);
    LaunchKernel(dim3{kQCtas + kKvCtas}, kThreads, dev, kSmem).config({.use_pdl = kUsePDL, .cluster_dim = std::optional{dim3{2, 1, 1}}})(
        kKernel, wqb_map, wuk_map, wqb_map, wqb_map, params);
  }
}

/// L2 prefetch of up to 6 regions (ptr, bytes) with `ctas` x 32 threads, PDL-launched; `anchor` names the device.
inline void glm54_front_l2_prefetch(
    tvm::ffi::TensorView anchor,
    int64_t p0, int64_t b0, int64_t p1, int64_t b1, int64_t p2, int64_t b2,
    int64_t p3, int64_t b3, int64_t p4, int64_t b4, int64_t p5, int64_t b5,
    int64_t ctas, int64_t chunk) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(anchor);
  device::glm54_front_qb::PfParams pp{};
  const int64_t ps[6] = {p0, p1, p2, p3, p4, p5}, bs[6] = {b0, b1, b2, b3, b4, b5};
  for (int i = 0; i < 6; ++i) {
    CHECK_HOST(ps[i] % 16 == 0 && bs[i] >= 0) << "prefetch region " << i << " misaligned";
    pp.ptr[i] = reinterpret_cast<const uint8_t*>(ps[i]);
    pp.bytes[i] = static_cast<uint64_t>(bs[i]) & ~uint64_t{15};
  }
  CHECK_HOST(chunk >= 16 && chunk % 16 == 0 && ctas >= 1);
  pp.chunk = static_cast<uint32_t>(chunk);
  LaunchKernel(dim3{static_cast<uint32_t>(ctas)}, 32u, device.unwrap())
      .enable_pdl(true)(device::glm54_front_qb::front_l2_prefetch_kernel, pp);
}

/// `ctas` x 128 threads spinning `ns`; `smem` bytes of dynamic SMEM per CTA (e.g. 152 x 200 KB: a predecessor that
/// keeps every SM's SMEM, so big-SMEM dependents only land when it ends).
inline void glm54_front_bench_spin(tvm::ffi::TensorView stamps, int64_t ns, int64_t ctas, int64_t smem) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(stamps);
  const DLDevice dev = device.unwrap();
  CHECK_HOST(smem >= 0 && smem <= 220 * 1024);
  runtime::set_max_dynamic_smem_per_device<device::glm54_front_qb::front_bench_spin_kernel>(dev, 220 * 1024);
  LaunchKernel(dim3{static_cast<uint32_t>(ctas)}, 128u, dev, static_cast<std::size_t>(smem))(
      device::glm54_front_qb::front_bench_spin_kernel,
      static_cast<unsigned long long*>(stamps.data_ptr()),
      static_cast<unsigned long long>(ns));
}

inline void glm54_front_bench_stamp(tvm::ffi::TensorView stamps) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(stamps);
  LaunchKernel(dim3{1u}, 32u, device.unwrap())(
      device::glm54_front_qb::front_bench_stamp_kernel, static_cast<unsigned long long*>(stamps.data_ptr()));
}

}  // namespace sglang
