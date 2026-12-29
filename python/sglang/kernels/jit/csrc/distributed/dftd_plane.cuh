// dftd: an own Lamport push plane for groups the shared push plane cannot host (world > 16, e.g. DEP32), and its
// two LM-head collectives under attention DP:
//   ag   hidden rows [R, H] per rank -> [W * R, H] rank-major (multicast store when the plane has a multicast VA and
//        W >= 8, else one unicast store per peer), the stacked all-gather of the TP LM head all-to-all path;
//   a2a  vocab-shard logits [W * R, S] -> this rank's [R, V] FP32 (dftd_a2a_push_kernel, fused unstack + cast).
// The plane: every rank owns 2 * W slots of slot_bytes (two phases x one producer slot per peer) in torch symmetric
// memory, zero-filled before first use, plus a rank-local EpochCounter; both kernels restore the pos-zero marker and
// commit the epoch, so they alternate phases on one counter. Exact: values move bit for bit (+0.0 pairs may arrive as
// (-0.0, +0.0), IEEE-equal).
#pragma once
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "dftd_a2a.cuh"

namespace sglang {

template <uint32_t kWorldSize>
struct DftdAGParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t rank;
  uint32_t block_vecs;  // R * H / 8: 16-byte vectors of one rank's block
  PushWorkSpace<kWorldSize> ws;
};

template <bool kUsePDL, uint32_t kWorldSize, bool kMulticast>
__global__ __launch_bounds__(kDftdA2ACTASize, 1) void dftd_ag_push_kernel(
    const __grid_constant__ DftdAGParams<kWorldSize> params) {
  using namespace device;
  using T = bf16_t;
  constexpr uint32_t kVecSize = 16 / sizeof(T);
  using vec_t = device::AlignedVector<packed_t<T>, kVecSize / 2>;
  using Lamport = distributed::LamportTrait<T, kVecSize, /*kAtom=*/4>;

  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;
  const auto num_threads = blockDim.x * gridDim.x;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // Push: this rank's block into slot `rank` of every rank's current phase.
  for (auto vid = global_tid; vid < params.block_vecs; vid += num_threads) {
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
    if constexpr (kMulticast) {
      ptx::st_multimem_16B(vec, params.ws.mc_workspace + epoch.slot_offset(params.rank), vid);
    } else {
#pragma unroll 4
      for (uint32_t dst = 0; dst < kWorldSize; ++dst) {
        ptx::st_relaxed_16B(vec, epoch.slot_ptr(dst, params.rank), vid);
      }
    }
  }

  const auto poll_base = epoch.slot_ptr(params.rank);
  const auto slot_vecs = params.ws.slot_bytes / sizeof(vec_t);
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());
  PDLTriggerSecondary<kUsePDL>();

  // Poll: output vector vid = source block `src`, offset `within` (rank-major stacking).
  const auto num_vecs = params.block_vecs * kWorldSize;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    const auto src = vid / params.block_vecs;
    const auto within = vid - src * params.block_vecs;
    vec_t vec;
    do {
      ptx::ld_relaxed_16B(vec, poll_base, src * slot_vecs + within);
    } while (Lamport::has_pos_zero(vec.data()));
    ptx::st_global_16B(pos_zero_vec, poll_base, src * slot_vecs + within);
    vec.store(params.output, vid);
  }

  __syncthreads();
  epoch.commit();
}

template <bool kUsePDL>
struct DftdPlane {
  using TensorView = tvm::ffi::TensorView;

  template <uint32_t kWorldSize>
  static PushWorkSpace<kWorldSize> make_ws(TensorView peers, TensorView counter, int64_t mc, int64_t slot_bytes) {
    using namespace host;
    CHECK_HOST(peers.size(0) == kWorldSize) << peers.size(0) << " peers != " << kWorldSize;
    CHECK_HOST(2 * kWorldSize * slot_bytes <= std::numeric_limits<uint32_t>::max());
    const auto* p = static_cast<const int64_t*>(peers.data_ptr());
    PushWorkSpace<kWorldSize> ws{};
    for (uint32_t i = 0; i < kWorldSize; ++i) ws.workspaces[i] = reinterpret_cast<uint8_t*>(p[i]);
    ws.counter = static_cast<device::distributed::EpochCounter*>(counter.data_ptr());
    ws.mc_workspace = reinterpret_cast<uint8_t*>(mc);
    ws.slot_bytes = static_cast<uint32_t>(slot_bytes);
    return ws;
  }

  static uint32_t block_size_for(uint32_t num_vecs, uint32_t num_blocks) {
    for (const uint32_t bs : {128u, 256u, 384u, 512u}) {
      if (host::div_ceil(num_vecs, bs) <= num_blocks) return bs;
    }
    return kDftdA2ACTASize;
  }

  // peers: CPU int64 [W] (every rank's plane base), counter: CUDA [8 bytes] (rank-local EpochCounter)
  template <uint32_t kWorldSize>
  static void ag(TensorView peers, TensorView counter, int64_t mc, int64_t slot_bytes, int64_t rank,
                 int64_t num_blocks, TensorView in, TensorView out) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto H = SymbolicSize{"hidden"};
    auto WR = SymbolicSize{"world_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device_).verify(in);
    TensorMatcher({WR, H}).with_dtype<bf16_t>().with_device(device_).verify(out);
    const auto rows = static_cast<uint32_t>(R.unwrap());
    const auto hidden = static_cast<uint32_t>(H.unwrap());
    CHECK_HOST(WR.unwrap() == static_cast<int64_t>(rows) * kWorldSize);
    CHECK_HOST(hidden % 8 == 0);
    CHECK_HOST(static_cast<int64_t>(rows) * hidden * 2 <= slot_bytes) << rows << " x " << hidden << " > slot " << slot_bytes;
    CHECK_HOST(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0);
    const auto block_vecs = rows * hidden / 8;
    const auto params = DftdAGParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .rank = static_cast<uint32_t>(rank),
        .block_vecs = block_vecs,
        .ws = make_ws<kWorldSize>(peers, counter, mc, slot_bytes),
    };
    const auto blocks = static_cast<uint32_t>(num_blocks);
    const auto bs = block_size_for(block_vecs * kWorldSize, blocks);
    if (mc != 0) {  // the caller passes 0 to keep unicast stores
      LaunchKernel(blocks, bs, device_.unwrap()).enable_pdl(kUsePDL)(dftd_ag_push_kernel<kUsePDL, kWorldSize, true>, params);
    } else {
      LaunchKernel(blocks, bs, device_.unwrap()).enable_pdl(kUsePDL)(dftd_ag_push_kernel<kUsePDL, kWorldSize, false>, params);
    }
  }

  template <uint32_t kWorldSize>
  static void a2a(TensorView peers, TensorView counter, int64_t mc, int64_t slot_bytes, int64_t rank,
                  int64_t num_blocks, TensorView in, TensorView out) {
    using namespace host;
    auto S = SymbolicSize{"shard"};
    auto V = SymbolicSize{"vocab"};
    auto RW = SymbolicSize{"world_rows"};
    auto R = SymbolicSize{"rows"};
    auto LD = SymbolicSize{"ld_out"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({RW, S}).with_dtype<bf16_t>().with_device(device_).verify(in);
    TensorMatcher({R, V}).with_strides({LD, 1}).with_dtype<float>().with_device(device_).verify(out);
    const auto shard = static_cast<uint32_t>(S.unwrap());
    const auto vocab = static_cast<uint32_t>(V.unwrap());
    const auto rows = static_cast<uint32_t>(R.unwrap());
    CHECK_HOST(RW.unwrap() == static_cast<int64_t>(rows) * kWorldSize);
    CHECK_HOST(shard % 4 == 0) << "shard width " << shard << " must be a multiple of 4";
    CHECK_HOST(vocab <= shard * kWorldSize && vocab > shard * (kWorldSize - 1));
    CHECK_HOST(LD.unwrap() % 4 == 0);
    CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0);
    CHECK_HOST(static_cast<int64_t>(rows) * shard * 2 <= slot_bytes);
    // 16-byte vectors when the shard allows, else 8-byte (e.g. DEP64: 154880 / 64 = 2420)
    const bool wide = shard % 8 == 0;
    const auto row_vecs = shard / (wide ? 8 : 4);
    const auto block_vecs = rows * row_vecs;
    const auto num_vecs = block_vecs * kWorldSize;
    const auto params = DftdA2AParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .rank = static_cast<uint32_t>(rank),
        .shard = shard,
        .vocab = vocab,
        .ld_out = static_cast<uint32_t>(LD.unwrap()),
        .block_vecs = block_vecs,
        .num_vecs = num_vecs,
        .block_div = fast_mod_div_u32_t{block_vecs},
        .row_div = fast_mod_div_u32_t{row_vecs},
        .ws = make_ws<kWorldSize>(peers, counter, mc, slot_bytes),
    };
    const auto blocks = static_cast<uint32_t>(num_blocks);
    if (wide) {
      LaunchKernel(blocks, block_size_for(num_vecs, blocks), device_.unwrap())
          .enable_pdl(kUsePDL)(dftd_a2a_push_kernel<kUsePDL, kWorldSize, false, 16>, params);
    } else {
      LaunchKernel(blocks, block_size_for(num_vecs, blocks), device_.unwrap())
          .enable_pdl(kUsePDL)(dftd_a2a_push_kernel<kUsePDL, kWorldSize, false, 8>, params);
    }
  }

  // EHCOL: column-shard outputs [W * R, S] (BF16) -> this rank's [R, W * S] (BF16, contiguous), no cast.
  template <uint32_t kWorldSize>
  static void a2a_bf16(TensorView peers, TensorView counter, int64_t mc, int64_t slot_bytes, int64_t rank,
                       int64_t num_blocks, TensorView in, TensorView out) {
    using namespace host;
    auto S = SymbolicSize{"shard"};
    auto N = SymbolicSize{"width"};
    auto RW = SymbolicSize{"world_rows"};
    auto R = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({RW, S}).with_dtype<bf16_t>().with_device(device_).verify(in);
    TensorMatcher({R, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
    const auto shard = static_cast<uint32_t>(S.unwrap());
    const auto width = static_cast<uint32_t>(N.unwrap());
    const auto rows = static_cast<uint32_t>(R.unwrap());
    CHECK_HOST(RW.unwrap() == static_cast<int64_t>(rows) * kWorldSize);
    CHECK_HOST(shard % 8 == 0);
    CHECK_HOST(width == shard * kWorldSize) << width << " != " << shard << " x " << kWorldSize;
    CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0);
    CHECK_HOST(static_cast<int64_t>(rows) * shard * 2 <= slot_bytes);
    const auto row_vecs = shard / 8;
    const auto block_vecs = rows * row_vecs;
    const auto num_vecs = block_vecs * kWorldSize;
    const auto params = DftdA2AParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .rank = static_cast<uint32_t>(rank),
        .shard = shard,
        .vocab = width,
        .ld_out = width,
        .block_vecs = block_vecs,
        .num_vecs = num_vecs,
        .block_div = fast_mod_div_u32_t{block_vecs},
        .row_div = fast_mod_div_u32_t{row_vecs},
        .ws = make_ws<kWorldSize>(peers, counter, mc, slot_bytes),
    };
    const auto blocks = static_cast<uint32_t>(num_blocks);
    LaunchKernel(blocks, block_size_for(num_vecs, blocks), device_.unwrap())
        .enable_pdl(kUsePDL)(dftd_a2a_push_kernel<kUsePDL, kWorldSize, true>, params);
  }
};

}  // namespace sglang
