// dftd: Lamport push all-to-all of vocab-parallel LM-head logits under attention DP
// (TP LM head all-to-all), fused with the unstack and the BF16 -> FP32 cast.
//
// Input  [W * R, S] (BF16): rank-major row blocks, block j = the R rows of DP rank j
//        projected through this rank's vocab shard of width S.
// Output [R, V] (FP32, row stride ld_out): this rank's R rows over the whole
//        vocabulary; source rank i's shard lands in columns [i * S, i * S + S) & [0, V).
// Exact: the values are the shard logits, cast (exactly) to FP32. The Lamport
// marker may turn a pair of +0.0 values into (-0.0, +0.0): IEEE-equal.
//
// Slot (dst, src) of the push plane receives rank src's [R, S] block for rank dst,
// laid out row-major from the slot start; R * S * sizeof(T) must fit one slot.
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

namespace sglang {

using device::distributed::PushWorkSpace;
using device::math::fast_mod_div_u32_t;

template <uint32_t kWorldSize>
struct DftdA2AParams {
  const void* __restrict__ input;
  void* __restrict__ output;  // FP32, or BF16 with kOutBF16 (then vocab == W * shard)
  uint32_t rank;
  uint32_t shard;         // S (elements)
  uint32_t vocab;         // V
  uint32_t ld_out;        // output row stride (elements)
  uint32_t block_vecs;    // R * S / 8: 16-byte vectors per [R, S] block
  uint32_t num_vecs;      // W * block_vecs
  fast_mod_div_u32_t block_div;  // by block_vecs
  fast_mod_div_u32_t row_div;    // by S / 8
  PushWorkSpace<kWorldSize> ws;
};

inline constexpr uint32_t kDftdA2ACTASize = 1024;

// kVecBytes 16 (shard % 8 == 0) or 8 (shard % 4 == 0, e.g. DEP64's 154880 / 64 = 2420).
template <bool kUsePDL, uint32_t kWorldSize, bool kOutBF16 = false, uint32_t kVecBytes = 16>
__global__ __launch_bounds__(kDftdA2ACTASize, 1) void dftd_a2a_push_kernel(
    const __grid_constant__ DftdA2AParams<kWorldSize> params) {
  using namespace device;
  using T = bf16_t;
  static_assert(kVecBytes == 16 || kVecBytes == 8);
  constexpr uint32_t kVecSize = kVecBytes / sizeof(T);  // 8 (or 4) BF16 per vector
  using vec_t = device::AlignedVector<packed_t<T>, kVecSize / 2>;
  using Lamport = distributed::LamportTrait<T, kVecSize, /*kAtom=*/4>;

  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;
  const auto num_threads = blockDim.x * gridDim.x;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // Push: vector vid of the input belongs to destination block j at offset `within`.
  for (auto vid = global_tid; vid < params.num_vecs; vid += num_threads) {
    const auto [dst, within] = math::div(vid, params.block_div);
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
    if constexpr (kVecBytes == 16) {
      ptx::st_relaxed_16B(vec, epoch.slot_ptr(dst, params.rank), within);
    } else {
      ptx::st_relaxed_8B(vec, epoch.slot_ptr(dst, params.rank), within);
    }
  }

  const auto poll_base = epoch.slot_ptr(params.rank);
  const auto slot_vecs = params.ws.slot_bytes / sizeof(vec_t);
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());
  PDLTriggerSecondary<kUsePDL>();

  // Poll: vector vid of the output space comes from source block `src`.
  for (auto vid = global_tid; vid < params.num_vecs; vid += num_threads) {
    const auto [src, within] = math::div(vid, params.block_div);
    const auto [row, cvec] = math::div(within, params.row_div);
    vec_t vec;
    if constexpr (kVecBytes == 16) {
      do {
        ptx::ld_relaxed_16B(vec, poll_base, src * slot_vecs + within);
      } while (Lamport::has_pos_zero(vec.data()));
      ptx::st_global_16B(pos_zero_vec, poll_base, src * slot_vecs + within);
    } else {
      do {
        ptx::ld_relaxed_8B(vec, poll_base, src * slot_vecs + within);
      } while (Lamport::has_pos_zero(vec.data()));
      ptx::st_relaxed_8B(pos_zero_vec, poll_base, src * slot_vecs + within);
    }
    const auto col = src * params.shard + cvec * kVecSize;
    if constexpr (kOutBF16) {
      // BF16 out (EHCOL): every shard is full width, the vector lands as received
      auto* dst_bf16 = static_cast<T*>(params.output) + static_cast<size_t>(row) * params.ld_out + col;
      vec.store(dst_bf16);
      continue;
    }
    float* dst_row = static_cast<float*>(params.output) + static_cast<size_t>(row) * params.ld_out;
    float vals[kVecSize];
#pragma unroll
    for (uint32_t k = 0; k < kVecSize / 2; ++k) {
      const auto [x, y] = cast<fp32x2_t>(vec[k]);
      vals[2 * k] = x;
      vals[2 * k + 1] = y;
    }
    if (col + kVecSize <= params.vocab) {
      auto* d4 = reinterpret_cast<float4*>(dst_row + col);
#pragma unroll
      for (uint32_t q = 0; q < kVecSize / 4; ++q) {
        d4[q] = make_float4(vals[4 * q], vals[4 * q + 1], vals[4 * q + 2], vals[4 * q + 3]);
      }
    } else {
#pragma unroll
      for (uint32_t k = 0; k < kVecSize; ++k) {
        if (col + k < params.vocab) dst_row[col + k] = vals[k];
      }
    }
  }

  __syncthreads();
  epoch.commit();
}

template <bool kUsePDL>
struct DftdA2A {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;

  template <uint32_t kWorldSize>
  static void run(CommunicatorRef comm, TensorView in, TensorView out) {
    using namespace host;
    const auto& push = comm->get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size << " != " << kWorldSize;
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
    const auto world_rows = static_cast<uint32_t>(RW.unwrap());
    CHECK_HOST(world_rows == rows * kWorldSize) << world_rows << " input rows != " << rows << " x " << kWorldSize;
    CHECK_HOST(shard % 8 == 0) << "shard width " << shard << " must be a multiple of 8";
    CHECK_HOST(vocab <= shard * kWorldSize && vocab > shard * (kWorldSize - 1));
    CHECK_HOST(LD.unwrap() % 4 == 0) << "output row stride must keep 16-byte alignment";
    CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0);
    CHECK_HOST(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0);
    const auto block_bytes = static_cast<int64_t>(rows) * shard * 2;
    CHECK_HOST(block_bytes <= push.slot_bytes) << block_bytes << " > push slot " << push.slot_bytes;
    const auto row_vecs = shard / 8;
    const auto block_vecs = rows * row_vecs;
    const auto num_vecs = block_vecs * kWorldSize;
    const auto params = DftdA2AParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .rank = push.rank,
        .shard = shard,
        .vocab = vocab,
        .ld_out = static_cast<uint32_t>(LD.unwrap()),
        .block_vecs = block_vecs,
        .num_vecs = num_vecs,
        .block_div = fast_mod_div_u32_t{block_vecs},
        .row_div = fast_mod_div_u32_t{row_vecs},
        .ws = push.get_workspace<kWorldSize>(/*size=*/0),
    };
    // As the push all-gather: the plane's default grid (one block per SM), the
    // smallest block that covers the vectors in one wave. Every rank sees the same
    // shapes, so every rank launches the same grid.
    const auto num_blocks = static_cast<uint32_t>(push.default_blocks);
    uint32_t block_size = kDftdA2ACTASize;
    for (const uint32_t bs : {128u, 256u, 384u, 512u}) {
      if (div_ceil(num_vecs, bs) <= num_blocks) {
        block_size = bs;
        break;
      }
    }
    LaunchKernel(num_blocks, block_size, device_.unwrap()).enable_pdl(kUsePDL)(
        dftd_a2a_push_kernel<kUsePDL, kWorldSize>, params);
  }
};

}  // namespace sglang
