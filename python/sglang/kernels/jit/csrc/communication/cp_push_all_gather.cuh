// Zero-copy push CP AllGather (pfk-8; SGLANG_PFK8_AG_SLOT_MB > 0, default off). Bit-exact for any dtype.
//
// For the large rank-major gathers that do not fit the 24 MiB cp_mnnvl / one-shot slot (the CP4 MoE fp8 hidden:
// 4096 x 6144 B per rank -> 100.7 MB), which otherwise go to NCCL. The gathered tensor IS this rank's symmetric slab
// (the caller returns a view of it), so there is no staging slot and no copy-out:
//   - entry: thread t < W (t != rank) of block b stores epoch e into peer t's entry[b][rank] (st.release.sys) and
//     spins (ld.acquire.sys) on its own entry[b][t] >= e. Peer t's block b running call e means every earlier kernel
//     on peer t's stream has completed (no PDL on this kernel), in particular every reader of call e - 1's output
//     that lives in t's slab, so rank r may overwrite it;
//   - push: block b stores its slice of the local shard (16 B vectors, 4 in flight per thread) into every rank's
//     slab at offset rank * shard_bytes (own slab included: the own rows of the gathered output);
//   - publish: CTA barrier, then thread t stores e into peer t's data[b][rank] (st.release.sys) and spins on its
//     own data[b][t] >= e (ld.acquire.sys), then a CTA barrier. When the kernel completes on rank q, every block of q
//     has acquired every peer's slice, so later kernels on q's stream read the whole gathered slab.
// The epoch is a rank-local per-block device counter incremented by every call (CUDA-graph-replay safe, no flag
// reset). Requirements (as the one-shot kernel): stream order on each rank, every block every call, the same
// gridDim.x and the same call sequence on every rank, one stream for this channel, and every reader of a gathered
// output stream-ordered before the next call (the slab is overwritten by the next call).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::cp_push {

inline constexpr uint32_t kThreads = 512;

struct Params {
  const uint4* __restrict__ src;
  // [2 * world] int64: slab base of rank q as mapped on this rank, then the flag base of rank q
  // (entry [max_blocks][world] u32, then data [max_blocks][world] u32) as mapped on this rank.
  const int64_t* __restrict__ ptr_table;
  uint32_t* __restrict__ epoch;  // rank-local [gridDim.x]
  uint64_t shard_vecs;           // local shard bytes / 16
  uint32_t data_flag_off;        // u32 offset of the data flags from the flag base (= max_blocks * world)
  uint32_t rank;
};

SGL_DEVICE void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

// Thread t < W (t != rank): store e into peer t's flags[off + b * W + rank], spin until own flags[off + b * W + t]
// >= e. CTA barriers on both sides order every thread's memory operations around the exchange.
template <uint32_t kWorldSize>
SGL_DEVICE void exchange(const Params& p, uint32_t off, uint32_t e) {
  __syncthreads();
  const uint32_t t = threadIdx.x;
  if (t < kWorldSize && t != p.rank) {
    const uint64_t slot = static_cast<uint64_t>(off) + static_cast<uint64_t>(blockIdx.x) * kWorldSize;
    auto* peer_flags = reinterpret_cast<uint32_t*>(p.ptr_table[kWorldSize + t]);
    st_release_sys_u32(peer_flags + slot + p.rank, e);
    const auto* my_flags = reinterpret_cast<const uint32_t*>(p.ptr_table[kWorldSize + p.rank]);
    const uint32_t* f = my_flags + slot + t;
    while (static_cast<int32_t>(device::ptx::load_acquire_sys(f) - e) < 0) {
    }
  }
  __syncthreads();
}

template <uint32_t kWorldSize, uint32_t kUnroll>
__global__ void __launch_bounds__(kThreads) cp_push_all_gather_rank_major_kernel(const __grid_constant__ Params p) {
  const uint32_t e = p.epoch[blockIdx.x] + 1u;
  const uint64_t b_lo = (p.shard_vecs * blockIdx.x) / gridDim.x;
  const uint64_t b_hi = (p.shard_vecs * (blockIdx.x + 1)) / gridDim.x;
  const uint64_t my_off = static_cast<uint64_t>(p.rank) * p.shard_vecs;

  uint4* slab[kWorldSize];
#pragma unroll
  for (uint32_t q = 0; q < kWorldSize; ++q) {
    slab[q] = reinterpret_cast<uint4*>(p.ptr_table[q]) + my_off;
  }

  exchange<kWorldSize>(p, 0u, e);  // entry: every peer's readers of the previous output are done

  constexpr uint64_t kStep = static_cast<uint64_t>(kThreads) * kUnroll;
  uint64_t v = b_lo + threadIdx.x;
  for (; v + (kUnroll - 1) * kThreads < b_hi; v += kStep) {
    uint4 val[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) val[u] = __ldg(p.src + v + u * kThreads);
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
#pragma unroll
      for (uint32_t q = 0; q < kWorldSize; ++q) slab[q][v + u * kThreads] = val[u];
    }
  }
  for (; v < b_hi; v += kThreads) {
    const uint4 val = __ldg(p.src + v);
#pragma unroll
    for (uint32_t q = 0; q < kWorldSize; ++q) slab[q][v] = val;
  }

  exchange<kWorldSize>(p, p.data_flag_off, e);  // publish this block's slice, wait for the peers' slices
  if (threadIdx.x == 0) p.epoch[blockIdx.x] = e;
}

}  // namespace device::cp_push

template <uint32_t kWorldSize>
struct CpPushAllGather {
  using TensorView = tvm::ffi::TensorView;

  // src: uint8 [shard_bytes] (16B aligned); ptr_table: uint8 view of the int64 [2 * world] table; epoch: uint8 view
  // of the int32 [>= max_blocks] counters. The output is the slab region [0, world * shard_bytes) of every rank.
  static void run_rank_major(
      TensorView src,
      TensorView ptr_table,
      TensorView epoch,
      int64_t slab_bytes,
      int64_t rank,
      int64_t num_blocks,
      int64_t max_blocks,
      int64_t unroll) {
    using namespace host;
    namespace d = device::cp_push;
    auto shard_bytes_s = SymbolicSize{"shard_bytes"};
    auto table_bytes_s = SymbolicSize{"table_bytes"};
    auto epoch_bytes_s = SymbolicSize{"epoch_bytes"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({shard_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(src);
    TensorMatcher({table_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(ptr_table);
    TensorMatcher({epoch_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(epoch);
    const uint64_t shard_bytes = static_cast<uint64_t>(shard_bytes_s.unwrap());
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0) << "shard_bytes must be positive and 16B aligned";
    CHECK_HOST(slab_bytes > 0 && shard_bytes * kWorldSize <= static_cast<uint64_t>(slab_bytes))
        << "gathered bytes exceed the push slab";
    CHECK_HOST(static_cast<uint64_t>(table_bytes_s.unwrap()) == 2 * kWorldSize * sizeof(int64_t)) << "bad ptr_table";
    CHECK_HOST(rank >= 0 && rank < static_cast<int64_t>(kWorldSize)) << "invalid rank";
    CHECK_HOST(num_blocks > 0 && num_blocks <= max_blocks) << "num_blocks exceeds max_blocks";
    CHECK_HOST(static_cast<uint64_t>(max_blocks) * sizeof(uint32_t) <= static_cast<uint64_t>(epoch_bytes_s.unwrap()))
        << "max_blocks exceeds epoch buffer";
    const auto params = d::Params{
        .src = static_cast<const uint4*>(src.data_ptr()),
        .ptr_table = static_cast<const int64_t*>(ptr_table.data_ptr()),
        .epoch = static_cast<uint32_t*>(epoch.data_ptr()),
        .shard_vecs = shard_bytes / 16,
        .data_flag_off = static_cast<uint32_t>(max_blocks * kWorldSize),
        .rank = static_cast<uint32_t>(rank),
    };
    CHECK_HOST(unroll == 1 || unroll == 2 || unroll == 4 || unroll == 8) << "unroll must be 1, 2, 4 or 8";
    const auto launch = LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, dev.unwrap());
    switch (unroll) {
      case 1:
        launch(d::cp_push_all_gather_rank_major_kernel<kWorldSize, 1>, params);
        break;
      case 2:
        launch(d::cp_push_all_gather_rank_major_kernel<kWorldSize, 2>, params);
        break;
      case 8:
        launch(d::cp_push_all_gather_rank_major_kernel<kWorldSize, 8>, params);
        break;
      default:
        launch(d::cp_push_all_gather_rank_major_kernel<kWorldSize, 4>, params);
        break;
    }
  }
};

}  // namespace sglang
