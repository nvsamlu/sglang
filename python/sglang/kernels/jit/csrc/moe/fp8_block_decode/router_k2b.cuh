// K2b (mk2): the packed router grid also does the route grid's non-routing work, so the MoE is the router's own PDL
// secondary and the decode MoE chain is router -> MoE (two grids, one PDL boundary less than router -> route -> MoE).
//   CTAs [0, kNumCTAs) x grid_y:   tiny_mma_sigmoid_bias_packed's body, unchanged (the packed keys);
//   whole extra clusters per row:  after the PDL wait, job 0 zeroes the MoE counters and job 1 + t quantizes token t's
//                                  row to MXFP8 (route_packed_shared_amax_kernel's CTA 0 reset and CTAs 1 + t).
// The MoE (moe_fused_shared_k2_kernel) routes the packed keys in its prologue. Same bytes as the stock chain.
#pragma once

#include "../../gemm/tiny_gemm/mma.cuh"
#include "moe_fp8_block.cuh"

namespace sglang {

namespace device::fp8_block_moe {

struct RouterAuxParams {
  uint32_t* counters;
  const uint32_t* x;  // bf16 pairs, [T, kHidden / 2]
  uint8_t* x8;
  uint8_t* x_sf;
  uint32_t num_tokens;
  uint32_t aux_ctas_per_row;
};

template <class S, typename Trait, uint32_t kMTiles, bool kHalfM, bool kUsePDL>
__global__ __launch_bounds__(Trait::kBlockSize, Trait::kCTAsPerSM) void tiny_mma_sigmoid_bias_packed_aux_kernel(
    const __grid_constant__ TinyGEMMSigmoidBiasParams params, const __grid_constant__ RouterAuxParams aux) {
  constexpr uint32_t kNumCTAs = Trait::kNumTiles * Trait::kClusterSize;
  constexpr uint32_t kThreads = Trait::kBlockSize;
  static_assert((S::kHidden / 8) % kThreads == 0, "quant_mx8 needs full warps on every iteration");
  if (blockIdx.x >= kNumCTAs) {
    // whole clusters of aux CTAs: no cluster barrier here, none in the MMA CTAs' clusters waits for these
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
    const uint32_t tid = threadIdx.x;
    const uint32_t num_jobs = 1u + aux.num_tokens;
    const uint32_t stride = aux.aux_ctas_per_row * gridDim.y;
    for (uint32_t j = (blockIdx.x - kNumCTAs) + blockIdx.y * aux.aux_ctas_per_row; j < num_jobs; j += stride) {
      if (j == 0) {
        for (uint32_t i = tid; i < S::kMxCounterWords; i += kThreads) {
          aux.counters[i] = 0u;
        }
      } else {
        const uint32_t t = j - 1;
        for (uint32_t i = tid; i < S::kHidden / 8; i += kThreads) {
          AlignedVector<uint32_t, 4> v;
          v.load(aux.x + size_t(t) * (S::kHidden / 2), i);
          quant_mx8(v, i, aux.x8 + size_t(t) * S::kHidden, aux.x_sf + size_t(t) * (S::kHidden / 32));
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
      const uint32_t jobs_per_row = div_ceil(1u + num_tokens, grid_y);
      const uint32_t aux_ctas_per_row = div_ceil(jobs_per_row, kClusterSize) * kClusterSize;
      const device::fp8_block_moe::RouterAuxParams aux{counters, x_words, x8, x_sf, num_tokens, aux_ctas_per_row};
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
