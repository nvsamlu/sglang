// K2b (mk2): the packed router grid also does the route grid's non-routing work, so the MoE is the router's own PDL
// secondary and the decode MoE chain is router -> MoE (two grids, one PDL boundary less than router -> route -> MoE).
//   CTAs [0, kNumCTAs) x grid_y:   tiny_mma_sigmoid_bias_packed's body, unchanged (the packed keys);
//   whole extra clusters per row:  after the PDL wait, job 0 zeroes the MoE counters and job 1 + t quantizes token t's
//                                  row to MXFP8 (route_packed_shared_amax_kernel's CTA 0 reset and CTAs 1 + t).
// The MoE (moe_fused_shared_k2_kernel) routes the packed keys in its prologue. Same bytes as the stock chain.
#pragma once

#include "../../gemm/tiny_gemm/mma.cuh"
#include "moe_fp8_block.cuh"
#include <cstdlib>

namespace sglang {

namespace device::fp8_block_moe {

struct RouterAuxParams {
  uint32_t* counters;
  const uint32_t* x;  // bf16 pairs, [T, kHidden / 2]
  uint8_t* x8;
  uint8_t* x_sf;
  uint32_t num_tokens;
  uint32_t aux_ctas_per_row;
  // 0: token t's quant is job 1 + t, a load -> quant -> store loop. 1 + p (aux split, SGLANG_K2B_AUX_SPLIT): it is
  // 2^p jobs 1 + (t << p) + part, each loading all of its vectors before its first quant / store (same bytes).
  uint32_t split;
};

// Part `part` of token t's quant (kParts parts): the vectors (part * kPer + k) * kThreads + tid, k < kPer, i.e. the
// stock loop's iterations part * kPer .. part * kPer + kPer - 1 of thread tid; the loads all issue first (the x8
// stores may alias x for the compiler, so a load-quant-store loop pays an L2 round trip per iteration).
template <class S, uint32_t kThreads, uint32_t kParts>
SGL_DEVICE void aux_quant_part(const RouterAuxParams& aux, uint32_t t, uint32_t part, uint32_t tid) {
  constexpr uint32_t kPer = S::kHidden / 8 / kThreads / kParts;
  const uint32_t* const xr = aux.x + size_t(t) * (S::kHidden / 2);
  uint8_t* const x8 = aux.x8 + size_t(t) * S::kHidden;
  uint8_t* const sf = aux.x_sf + size_t(t) * (S::kHidden / 32);
  AlignedVector<uint32_t, 4> v[kPer];
#pragma unroll
  for (uint32_t k = 0; k < kPer; ++k) {
    v[k].load(xr, (part * kPer + k) * kThreads + tid);
  }
#pragma unroll
  for (uint32_t k = 0; k < kPer; ++k) {
    quant_mx8(v[k], (part * kPer + k) * kThreads + tid, x8, sf);
  }
}

template <class S, typename Trait, uint32_t kMTiles, bool kHalfM, bool kUsePDL>
__global__ __launch_bounds__(Trait::kBlockSize, Trait::kCTAsPerSM) void tiny_mma_sigmoid_bias_packed_aux_kernel(
    const __grid_constant__ TinyGEMMSigmoidBiasParams params, const __grid_constant__ RouterAuxParams aux) {
  constexpr uint32_t kNumCTAs = Trait::kNumTiles * Trait::kClusterSize;
  constexpr uint32_t kThreads = Trait::kBlockSize;
  constexpr uint32_t kIters = S::kHidden / 8 / kThreads;
  static_assert((S::kHidden / 8) % kThreads == 0, "quant_mx8 needs full warps on every iteration");
  if (blockIdx.x >= kNumCTAs) {
    // whole clusters of aux CTAs: no cluster barrier here, none in the MMA CTAs' clusters waits for these
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
    const uint32_t tid = threadIdx.x;
    const uint32_t log2_parts = aux.split > 0u ? aux.split - 1u : 0u;
    const uint32_t num_jobs = 1u + (aux.num_tokens << log2_parts);
    const uint32_t stride = aux.aux_ctas_per_row * gridDim.y;
    for (uint32_t j = (blockIdx.x - kNumCTAs) + blockIdx.y * aux.aux_ctas_per_row; j < num_jobs; j += stride) {
      if (j == 0) {
        for (uint32_t i = tid; i < S::kMxCounterWords; i += kThreads) {
          aux.counters[i] = 0u;
        }
      } else if (aux.split == 0u) {
        const uint32_t t = j - 1;
        for (uint32_t i = tid; i < S::kHidden / 8; i += kThreads) {
          AlignedVector<uint32_t, 4> v;
          v.load(aux.x + size_t(t) * (S::kHidden / 2), i);
          quant_mx8(v, i, aux.x8 + size_t(t) * S::kHidden, aux.x_sf + size_t(t) * (S::kHidden / 32));
        }
      } else {
        const uint32_t t = (j - 1) >> log2_parts, part = (j - 1) & ((1u << log2_parts) - 1u);
        if (log2_parts == 0u) {
          aux_quant_part<S, kThreads, 1>(aux, t, part, tid);
        } else if (log2_parts == 1u) {
          if constexpr (kIters % 2 == 0) aux_quant_part<S, kThreads, 2>(aux, t, part, tid);
        } else {
          if constexpr (kIters % 4 == 0) aux_quant_part<S, kThreads, 4>(aux, t, part, tid);
        }
      }
    }
    return;
  }
  tiny_mma_sigmoid_bias_packed_body<Trait, kMTiles, kHalfM, kUsePDL>(params);
}

}  // namespace device::fp8_block_moe

// MoE: an FP8BlockDecodeMoEFusedShared<...>; the router schedule (warps, cluster, token tiles) as the packed router's
// Python schedule picks it (tiny_gemm._mma_schedule), so the keys are bit-identical to tiny_gemm_sigmoid_bias_packed.
template <class MoE, uint32_t kNumWarps, uint32_t kClusterSize, uint32_t kMaxMTiles, bool kUsePDL>
struct FP8BlockDecodeMoEK2b {
  using Sh = typename MoE::Sh;
  using Router = TinyMMASigmoidBiasPackedKernel<Sh::kNumExperts, Sh::kHidden, kNumWarps, kClusterSize, kMaxMTiles, kUsePDL>;
  using Trait = typename Router::Trait;

  template <uint32_t kMTiles, bool kHalfM>
  static constexpr auto kernel = device::fp8_block_moe::tiny_mma_sigmoid_bias_packed_aux_kernel<Sh, Trait, kMTiles, kHalfM, kUsePDL>;

  // SGLANG_K2B_AUX_SPLIT (default 0): the aux CTAs' MXFP8 quant of x split over up to 4 jobs per token with hoisted
  // loads, so it no longer outlasts the MMA CTAs on the MoE's path. Same bytes. Read at every host launch (a toggle
  // takes effect at the next (re)capture).
  static bool k2b_aux_split() {
    const char* s = std::getenv("SGLANG_K2B_AUX_SPLIT");
    return s != nullptr && *s != '\0' && std::strtol(s, nullptr, 10) != 0;
  }

  // the grid's co-resident CTAs (the split's one-wave bound), for tests and benches
  static int64_t wave_ctas() {
    int device_id = 0;
    CHECK_CUDA(cudaGetDevice(&device_id));
    return static_cast<int64_t>(Router::s_wave_ctas(device_id));
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate_w,
      const tvm::ffi::TensorView gate_bias,
      const tvm::ffi::TensorView packed_ka,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView sh_w13,
      const tvm::ffi::TensorView sh_w13_scale,
      const tvm::ffi::TensorView sh_w2,
      const tvm::ffi::TensorView sh_w2_scale,
      const double routed_scaling_factor,
      const bool renormalize,
      const bool apply_scale,
      const int64_t expert_offset,
      const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView gemm2_out,
      const tvm::ffi::TensorView expanded_idx,
      const tvm::ffi::TensorView topk_weights,
      const int64_t sm_margin) {
    using namespace host;
    constexpr uint32_t N = Sh::kNumExperts, K = Sh::kHidden;
    SymbolicDevice dev;
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(Trait::kVecBytes).verify(gate_w);
    TensorMatcher({N}).with_strides({1}).with_dtype<fp32_t>().with_device<kDLCUDA>(dev).verify(gate_bias);
    CHECK_HOST(x.stride(0) % (Trait::kVecBytes / sizeof(bf16_t)) == 0);
    const auto prep = [&](DLDevice device,
                          uint32_t* counters,
                          const uint32_t* x_words,
                          uint8_t* x8,
                          uint8_t* x_sf,
                          uint32_t num_tokens) {
      const TinyGEMMSigmoidBiasParams params{
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const bf16_t*>(gate_w.data_ptr()),
          static_cast<const float*>(gate_bias.data_ptr()),
          static_cast<int64_t*>(packed_ka.data_ptr()),
          num_tokens,
          static_cast<uint32_t>(x.stride(0)),
      };
      const auto cluster = kClusterSize > 1 ? std::optional{dim3{kClusterSize, 1, 1}} : std::nullopt;
      // the stock launcher's tiling (a token's summation order never depends on it)
      uint32_t m_tiles = 1, grid_y = 1;
      bool half = num_tokens <= 4;
      if (!half) {
        const uint32_t num_m_tiles = div_ceil(num_tokens, Trait::kTileM);
        const uint32_t wave_rows = Router::s_wave_ctas(device.device_id) / Router::kNumCTAs;
        const uint32_t rows = std::max(div_ceil(num_m_tiles, kMaxMTiles), std::min(num_m_tiles, wave_rows));
        m_tiles = div_ceil(num_m_tiles, rows);
        grid_y = div_ceil(num_m_tiles, m_tiles);
      }
      // aux CTAs per grid row for (1 + num_tokens << log2_parts) jobs, whole clusters
      const auto aux_ctas = [&](uint32_t log2_parts) {
        return div_ceil(div_ceil(1u + (num_tokens << log2_parts), grid_y), kClusterSize) * kClusterSize;
      };
      // aux split (SGLANG_K2B_AUX_SPLIT): the most parts (4, 2, then 1) whose grid still fits one wave; every part
      // loads its vectors before its first quant. Off: the stock jobs (one per token, a load-quant-store loop).
      uint32_t split = 0;
      if (k2b_aux_split()) {
        constexpr uint32_t kIters = Sh::kHidden / 8 / Trait::kBlockSize;
        const uint32_t wave = Router::s_wave_ctas(device.device_id);
        uint32_t log2_parts = 2;
        for (; log2_parts > 0; --log2_parts) {
          if (kIters % (1u << log2_parts) == 0 && grid_y * (Router::kNumCTAs + aux_ctas(log2_parts)) <= wave) break;
        }
        split = 1u + log2_parts;
      }
      const uint32_t aux_ctas_per_row = aux_ctas(split > 0 ? split - 1 : 0);
      const device::fp8_block_moe::RouterAuxParams aux{
          counters, x_words, x8, x_sf, num_tokens, aux_ctas_per_row, split};
      const dim3 grid(Router::kNumCTAs + aux_ctas_per_row, grid_y);
      using Fn = void (*)(TinyGEMMSigmoidBiasParams, device::fp8_block_moe::RouterAuxParams);
      Fn fn = nullptr;
      if (half) {
        fn = kernel<1, true>;
      } else {
        switch (m_tiles) {
          case 1: fn = kernel<1, false>; break;
          case 2: fn = kernel<2, false>; break;
          case 3: fn = kernel<3, false>; break;
          case 4: fn = kernel<4, false>; break;
          default: CHECK_HOST(false) << "K2b: m_tiles " << m_tiles << " > 4 (num_tokens <= 32)";
        }
      }
      LaunchKernel(grid, Trait::kBlockSize, device).config({.use_pdl = kUsePDL, .cluster_dim = cluster})(fn, params, aux);
    };
    MoE::template packed_router_shared_impl<0, true>(
        nullptr,
        false,
        x,
        packed_ka,
        w13,
        w13_scale,
        w2,
        w2_scale,
        sh_w13,
        sh_w13_scale,
        sh_w2,
        sh_w2_scale,
        routed_scaling_factor,
        renormalize,
        apply_scale,
        expert_offset,
        workspace,
        gemm2_out,
        expanded_idx,
        topk_weights,
        sm_margin,
        prep);
  }
};

}  // namespace sglang
