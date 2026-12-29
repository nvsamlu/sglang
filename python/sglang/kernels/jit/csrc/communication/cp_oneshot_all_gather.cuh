// One-shot CP AllGather (pfk-4 L1; SGLANG_PFK4_CP_AG_ONESHOT=1, default off). Bit-exact for any dtype.
//
// Same contract as cp_mnnvl_all_gather.cuh (rank-major and fused-interleave AllGather of one 16B-aligned shard per
// rank, collectively agreed gridDim.x, one stream-exclusive channel per role stream), without its synchronisation
// cost (entry multicast barrier + publish multicast barrier + four fence.proxy.alias per call, ~30 us of a ~35 us
// small call on GB300):
//   - each rank stores its own shard slice straight into every peer's symmetric staging slot with plain unicast
//     peer stores (no multicast VA, so no multicast/unicast aliasing and no proxy fences), and its own rows straight
//     into dst;
//   - one system-scope release flag per (block, peer): block b of rank r stores epoch e into peer q's
//     flags[b][r] after a CTA barrier; block b of rank q waits for flags[b][r] >= e with an acquire load, then a CTA
//     barrier, then copies the peers' slices of its own slot into dst;
//   - staging is double-buffered by epoch parity and the epoch is a rank-local per-block counter that every call
//     increments (stream-ordered, CUDA-graph-replay safe), so no entry barrier and no flag reset:
//     before rank r writes parity (e & 1) of peer q's slot in call e, its block b already observed q's flags[b] for
//     epoch e - 1, which q set inside call e - 1, i.e. after q's kernel for call e - 2 (the last reader of that
//     parity) had completed on q's stream. The proof needs only stream order on each rank (no PDL on this kernel),
//     every block running the protocol every call (empty slices included) and the same gridDim.x on every rank.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <numeric>

namespace sglang {

namespace device::cp_oneshot {

inline constexpr uint32_t kThreads = 512;

struct Params {
  const uint8_t* __restrict__ src;
  uint8_t* __restrict__ dst;
  // [2 * world] int64: staging base of rank q as mapped on this rank (two halves of half_bytes, by epoch parity),
  // then the flag base of rank q ([gridDim.x][world] uint32) as mapped on this rank.
  const int64_t* __restrict__ ptr_table;
  uint32_t* __restrict__ epoch;  // rank-local [gridDim.x]
  uint64_t half_bytes;
  uint64_t shard_bytes;  // local shard bytes (multiple of 16)
  uint64_t row_bytes;    // interleave only (multiple of 4)
  uint32_t local_rows;   // interleave only
  uint32_t row_group;    // interleave only: rows per 16B-aligned group
  uint32_t rank;
};

SGL_DEVICE void st_release_sys(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

// Thread t < W (t != rank) publishes this block's epoch to peer t and waits for peer t's epoch; every thread's
// prior peer stores are ordered before the release by the CTA barrier, and every thread's later slot loads after
// the acquire by the second CTA barrier.
template <uint32_t kWorldSize>
SGL_DEVICE void publish_and_wait(const Params& p, uint32_t e) {
  __syncthreads();
  const uint32_t t = threadIdx.x;
  if (t < kWorldSize && t != p.rank) {
    auto* peer_flags = reinterpret_cast<uint32_t*>(p.ptr_table[kWorldSize + t]);
    st_release_sys(peer_flags + static_cast<uint64_t>(blockIdx.x) * kWorldSize + p.rank, e);
    const auto* my_flags = reinterpret_cast<const uint32_t*>(p.ptr_table[kWorldSize + p.rank]);
    const uint32_t* f = my_flags + static_cast<uint64_t>(blockIdx.x) * kWorldSize + t;
    while (static_cast<int32_t>(device::ptx::load_acquire_sys(f) - e) < 0) {
    }
  }
  __syncthreads();
}

template <uint32_t kWorldSize>
__global__ void __launch_bounds__(kThreads) cp_oneshot_all_gather_rank_major_kernel(const __grid_constant__ Params p) {
  using vec_t = device::AlignedVector<uint32_t, 4>;
  const uint32_t e = p.epoch[blockIdx.x] + 1u;
  const uint64_t par = static_cast<uint64_t>(e & 1u) * p.half_bytes;
  const uint64_t total_vecs = p.shard_bytes >> 4;
  const uint64_t b_lo = (total_vecs * blockIdx.x) / gridDim.x;
  const uint64_t b_hi = (total_vecs * (blockIdx.x + 1)) / gridDim.x;
  const uint64_t my_off = static_cast<uint64_t>(p.rank) * total_vecs;

  uint8_t* slot[kWorldSize];
#pragma unroll
  for (uint32_t q = 0; q < kWorldSize; ++q) {
    slot[q] = reinterpret_cast<uint8_t*>(p.ptr_table[q]) + par;
  }
  for (uint64_t v = b_lo + threadIdx.x; v < b_hi; v += kThreads) {
    vec_t val;
    device::ptx::ld_global_16B(val, p.src, v);
#pragma unroll
    for (uint32_t q = 0; q < kWorldSize; ++q) {
      device::ptx::st_global_16B(val, q == p.rank ? p.dst : slot[q], my_off + v);
    }
  }
  publish_and_wait<kWorldSize>(p, e);
  const uint8_t* mine = slot[p.rank];
#pragma unroll
  for (uint32_t q = 0; q < kWorldSize; ++q) {
    if (q == p.rank) continue;
    const uint64_t off = static_cast<uint64_t>(q) * total_vecs;
    for (uint64_t v = b_lo + threadIdx.x; v < b_hi; v += kThreads) {
      vec_t val;
      device::ptx::ld_global_16B(val, mine, off + v);
      device::ptx::st_global_16B(val, p.dst, off + v);
    }
  }
  if (threadIdx.x == 0) p.epoch[blockIdx.x] = e;
}

// Weak coherent 4B load (never the non-coherent read-only path: the staging slot is written by peers during the
// kernel; ordering comes from the acquire + CTA barrier in publish_and_wait).
SGL_DEVICE uint32_t ld_global_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// Rows [r_lo, r_hi) of one rank-major shard at `base` -> interleaved dst rows (local_r * W + src_rank).
template <uint32_t kWorldSize, bool kRow16Aligned>
SGL_DEVICE void scatter_rows(
    const uint8_t* base,
    uint8_t* __restrict__ dst,
    uint32_t src_rank,
    uint64_t row_bytes,
    uint64_t r_lo,
    uint64_t r_hi) {
  const uint64_t n_rows = r_hi - r_lo;
  if constexpr (kRow16Aligned) {
    using vec_t = device::AlignedVector<uint32_t, 4>;
    const uint64_t row_vecs = row_bytes >> 4;
    const uint64_t total = n_rows * row_vecs;
    for (uint64_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const uint64_t v = idx % row_vecs;
      const uint64_t lr = r_lo + idx / row_vecs;
      vec_t val;
      device::ptx::ld_global_16B(val, base, ((lr * row_bytes) >> 4) + v);
      device::ptx::st_global_16B(val, dst, (((lr * kWorldSize + src_rank) * row_bytes) >> 4) + v);
    }
  } else {
    const uint64_t row_u32 = row_bytes >> 2;
    const uint64_t total = n_rows * row_u32;
    const auto* const s32 = reinterpret_cast<const uint32_t*>(base);
    auto* const d32 = reinterpret_cast<uint32_t*>(dst);
    for (uint64_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const uint64_t w = idx % row_u32;
      const uint64_t lr = r_lo + idx / row_u32;
      d32[(lr * kWorldSize + src_rank) * row_u32 + w] = ld_global_u32(s32 + lr * row_u32 + w);
    }
  }
}

template <uint32_t kWorldSize, bool kRow16Aligned>
__global__ void __launch_bounds__(kThreads) cp_oneshot_all_gather_interleave_kernel(const __grid_constant__ Params p) {
  using vec_t = device::AlignedVector<uint32_t, 4>;
  const uint32_t e = p.epoch[blockIdx.x] + 1u;
  const uint64_t par = static_cast<uint64_t>(e & 1u) * p.half_bytes;
  const uint64_t group_rows = p.row_group;
  const uint64_t group_vecs = (group_rows * p.row_bytes) >> 4;
  const uint64_t total_groups = p.local_rows / group_rows;
  const uint64_t g_lo = (total_groups * blockIdx.x) / gridDim.x;
  const uint64_t g_hi = (total_groups * (blockIdx.x + 1)) / gridDim.x;
  const uint64_t v_lo = g_lo * group_vecs;
  const uint64_t v_hi = g_hi * group_vecs;
  const uint64_t total_vecs = total_groups * group_vecs;
  const uint64_t my_off = static_cast<uint64_t>(p.rank) * total_vecs;

  uint8_t* slot[kWorldSize];
#pragma unroll
  for (uint32_t q = 0; q < kWorldSize; ++q) {
    slot[q] = reinterpret_cast<uint8_t*>(p.ptr_table[q]) + par;
  }
  // push this block's slice of the shard (rank-major slot layout) to every peer
  for (uint64_t v = v_lo + threadIdx.x; v < v_hi; v += kThreads) {
    vec_t val;
    device::ptx::ld_global_16B(val, p.src, v);
#pragma unroll
    for (uint32_t q = 0; q < kWorldSize; ++q) {
      if (q != p.rank) device::ptx::st_global_16B(val, slot[q], my_off + v);
    }
  }
  // own rows straight into dst
  scatter_rows<kWorldSize, kRow16Aligned>(p.src, p.dst, p.rank, p.row_bytes, g_lo * group_rows, g_hi * group_rows);
  publish_and_wait<kWorldSize>(p, e);
  const uint8_t* mine = slot[p.rank];
#pragma unroll
  for (uint32_t q = 0; q < kWorldSize; ++q) {
    if (q == p.rank) continue;
    scatter_rows<kWorldSize, kRow16Aligned>(
        mine + static_cast<uint64_t>(q) * p.shard_bytes, p.dst, q, p.row_bytes, g_lo * group_rows, g_hi * group_rows);
  }
  if (threadIdx.x == 0) p.epoch[blockIdx.x] = e;
}

}  // namespace device::cp_oneshot

template <uint32_t kWorldSize>
struct CpOneshotAllGather {
  using TensorView = tvm::ffi::TensorView;

  // ptr_table: uint8 view of the int64 [2 * world] table; epoch: uint8 view of the int32 [>= num_blocks] counters.
  static device::cp_oneshot::Params make_params(
      TensorView src,
      TensorView dst,
      TensorView ptr_table,
      TensorView epoch,
      int64_t half_bytes,
      int64_t rank,
      int64_t num_blocks,
      host::SymbolicDevice& dev,
      uint64_t& shard_bytes_out) {
    using namespace host;
    auto shard_bytes_s = SymbolicSize{"shard_bytes"};
    auto dst_bytes_s = SymbolicSize{"dst_bytes"};
    auto table_bytes_s = SymbolicSize{"table_bytes"};
    auto epoch_bytes_s = SymbolicSize{"epoch_bytes"};
    TensorMatcher({shard_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(src);
    TensorMatcher({dst_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(dst);
    TensorMatcher({table_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(ptr_table);
    TensorMatcher({epoch_bytes_s}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(epoch);
    const uint64_t shard_bytes = static_cast<uint64_t>(shard_bytes_s.unwrap());
    const uint64_t dst_bytes = static_cast<uint64_t>(dst_bytes_s.unwrap());
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0) << "shard_bytes must be positive and 16B aligned";
    CHECK_HOST(dst_bytes % kWorldSize == 0 && dst_bytes / kWorldSize == shard_bytes) << "dst_bytes mismatch";
    CHECK_HOST(half_bytes > 0 && dst_bytes <= static_cast<uint64_t>(half_bytes)) << "dst_bytes exceeds half slot";
    CHECK_HOST(static_cast<uint64_t>(table_bytes_s.unwrap()) == 2 * kWorldSize * sizeof(int64_t)) << "bad ptr_table";
    CHECK_HOST(rank >= 0 && rank < static_cast<int64_t>(kWorldSize)) << "invalid rank";
    CHECK_HOST(
        num_blocks > 0 && static_cast<uint64_t>(num_blocks) * sizeof(uint32_t) <=
                              static_cast<uint64_t>(epoch_bytes_s.unwrap()))
        << "num_blocks exceeds epoch buffer";
    shard_bytes_out = shard_bytes;
    return ::sglang::device::cp_oneshot::Params{
        .src = static_cast<const uint8_t*>(src.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .ptr_table = static_cast<const int64_t*>(ptr_table.data_ptr()),
        .epoch = static_cast<uint32_t*>(epoch.data_ptr()),
        .half_bytes = static_cast<uint64_t>(half_bytes),
        .shard_bytes = shard_bytes,
        .row_bytes = 0,
        .local_rows = 0,
        .row_group = 0,
        .rank = static_cast<uint32_t>(rank),
    };
  }

  static void run_rank_major(
      TensorView src,
      TensorView dst,
      TensorView ptr_table,
      TensorView epoch,
      int64_t half_bytes,
      int64_t rank,
      int64_t num_blocks) {
    using namespace host;
    namespace d = device::cp_oneshot;
    uint64_t shard_bytes = 0;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const auto params = make_params(src, dst, ptr_table, epoch, half_bytes, rank, num_blocks, device, shard_bytes);
    LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
        d::cp_oneshot_all_gather_rank_major_kernel<kWorldSize>, params);
  }

  static void run_interleave(
      TensorView src,
      TensorView dst,
      TensorView ptr_table,
      TensorView epoch,
      int64_t half_bytes,
      int64_t rank,
      int64_t local_rows,
      int64_t row_bytes,
      int64_t num_blocks) {
    using namespace host;
    namespace d = device::cp_oneshot;
    uint64_t shard_bytes = 0;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto params = make_params(src, dst, ptr_table, epoch, half_bytes, rank, num_blocks, device, shard_bytes);
    CHECK_HOST(
        local_rows > 0 && local_rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) && row_bytes > 0 &&
        row_bytes % 4 == 0)
        << "invalid row geometry";
    const uint64_t local_rows_u = static_cast<uint64_t>(local_rows);
    const uint64_t row_bytes_u = static_cast<uint64_t>(row_bytes);
    const uint32_t row_group = static_cast<uint32_t>(16 / std::gcd(row_bytes_u, uint64_t(16)));
    CHECK_HOST(local_rows_u % row_group == 0) << "local_rows must be a multiple of row_group";
    CHECK_HOST(shard_bytes % local_rows_u == 0 && shard_bytes / local_rows_u == row_bytes_u)
        << "shard_bytes != local_rows * row_bytes";
    params.row_bytes = row_bytes_u;
    params.local_rows = static_cast<uint32_t>(local_rows_u);
    params.row_group = row_group;
    if (row_bytes_u % 16 == 0) {
      LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
          d::cp_oneshot_all_gather_interleave_kernel<kWorldSize, true>, params);
    } else {
      LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
          d::cp_oneshot_all_gather_interleave_kernel<kWorldSize, false>, params);
    }
  }
};

}  // namespace sglang
