// pfk-2: GPU-driven MLA host-dedup load-back. After the owner rank of a layer loads it host -> device (its layer
// stripe), every other rank PULLS the rows straight from the owner's KV / indexer-K pool over NVLink into its own pool
// at its own row indices. Ordering is GPU-side only: the owner's h2d stream releases a per-layer flag (= load epoch)
// at system scope after the layer's H2D; the pull kernel's thread 0 acquires it before any row is read. No slot ring,
// no CPU handshake, one launch per layer, so the whole load is enqueued in a few ms and the forward's per-layer event
// waits overlap it. Rows are copied verbatim (bit-exact).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace device::mla_dedup_pull {

inline constexpr uint32_t kThreads = 512;
inline constexpr uint32_t kMaxDescs = 3;
inline constexpr uint32_t kUnroll = 8;

struct Desc {
  uint8_t* dst;            // local pool layer base
  const uint8_t* src;      // owner's pool layer base (IPC-mapped peer memory)
  const int64_t* src_idx;  // owner's row indices for this load (IPC-mapped ring slot)
  const int64_t* dst_idx;  // local row indices for this load
  const uint32_t* flag;    // owner's flag for this transfer layer (IPC-mapped)
  uint64_t rows;
  uint64_t row_bytes;  // multiple of 16
};

struct Params {
  Desc d[kMaxDescs];
  uint32_t n;
  uint32_t epoch;
  uint64_t timeout_ns;  // 0: wait forever
  uint32_t* status;     // host-mapped [failed tag, epoch, waited ms, owner flag value] (written on timeout only)
  uint32_t tag;         // 1 + transfer layer id
};

SGL_DEVICE uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE uint64_t global_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE void st_relaxed_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void __launch_bounds__(kThreads) pull_kernel(const __grid_constant__ Params p) {
  __shared__ uint32_t s_abort;
  if (threadIdx.x == 0) {
    uint32_t abort = 0;
    const uint64_t t0 = p.timeout_ns ? global_timer_ns() : 0;
    for (uint32_t k = 0; k < p.n && !abort; ++k) {
      // Wrap-safe ">= epoch": an owner already on a later load still holds this load's rows.
      uint32_t v;
      while (static_cast<int32_t>((v = ld_acquire_sys(p.d[k].flag)) - p.epoch) < 0) {
        if (p.timeout_ns && global_timer_ns() - t0 > p.timeout_ns) {
          // Watchdog: the owner never released this layer. Copy nothing (the host aborts before this load's KV
          // is used for any output) and report it through host-mapped memory instead of hanging the stream.
          if (p.status != nullptr) {
            st_relaxed_sys(p.status + 1, p.epoch);
            st_relaxed_sys(p.status + 2, static_cast<uint32_t>((global_timer_ns() - t0) / 1000000ull));
            st_relaxed_sys(p.status + 3, v);
            __threadfence_system();
            st_relaxed_sys(p.status, p.tag);
          }
          abort = 1;
          break;
        }
        __nanosleep(256);
      }
    }
    s_abort = abort;
  }
  __syncthreads();
  if (s_abort) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t warp = (static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x) >> 5;
  const uint64_t nwarps = (static_cast<uint64_t>(gridDim.x) * kThreads) >> 5;
  for (uint32_t k = 0; k < p.n; ++k) {
    const Desc& d = p.d[k];
    const uint64_t vecs = d.row_bytes >> 4;
    for (uint64_t r = warp; r < d.rows; r += nwarps) {
      int64_t si = 0, di = 0;
      if (lane == 0) {
        si = static_cast<int64_t>(__ldcg(reinterpret_cast<const long long*>(d.src_idx + r)));
        di = d.dst_idx[r];
      }
      si = __shfl_sync(0xffffffffu, si, 0);
      di = __shfl_sync(0xffffffffu, di, 0);
      const uint4* s = reinterpret_cast<const uint4*>(d.src + static_cast<uint64_t>(si) * d.row_bytes);
      uint4* t = reinterpret_cast<uint4*>(d.dst + static_cast<uint64_t>(di) * d.row_bytes);
      // kUnroll independent 16 B loads per lane in flight before their stores: a plain load->store loop keeps one
      // NVLink round trip in flight per lane (the store may alias the next load), which capped the pull at ~110 GB/s.
      uint64_t v = lane;
      for (; v + 32u * (kUnroll - 1) < vecs; v += 32u * kUnroll) {
        uint4 buf[kUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) buf[u] = __ldcg(s + v + 32u * u);
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) t[v + 32u * u] = buf[u];
      }
      for (; v < vecs; v += 32) {
        t[v] = __ldcg(s + v);
      }
    }
  }
}

__global__ void signal_kernel(uint32_t* flag, uint32_t epoch) {
  // Runs after this layer's H2D kernels in stream order; publish them system-wide, then the epoch.
  __threadfence_system();
  st_release_sys(flag, epoch);
}

}  // namespace device::mla_dedup_pull

struct MlaDedupPull {
  using TensorView = tvm::ffi::TensorView;

  static void pull(
      TensorView anchor,  // the local int32 flag array: names the device (launch on the current stream)
      int64_t n,
      int64_t epoch,
      int64_t num_blocks,
      int64_t timeout_ns,
      int64_t status_ptr,
      int64_t tag,
      int64_t dst0, int64_t src0, int64_t sidx0, int64_t didx0, int64_t flag0, int64_t rows0, int64_t rb0,
      int64_t dst1, int64_t src1, int64_t sidx1, int64_t didx1, int64_t flag1, int64_t rows1, int64_t rb1,
      int64_t dst2, int64_t src2, int64_t sidx2, int64_t didx2, int64_t flag2, int64_t rows2, int64_t rb2) {
    using namespace host;
    namespace d = device::mla_dedup_pull;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto na = SymbolicSize{"anchor"};
    TensorMatcher({na}).with_dtype<int32_t>().with_device(device).verify(anchor);
    CHECK_HOST(n >= 1 && n <= static_cast<int64_t>(d::kMaxDescs)) << "mla_dedup_pull: n=" << n;
    auto mk = [](int64_t dst, int64_t src, int64_t sidx, int64_t didx, int64_t flag, int64_t rows, int64_t rb) {
      return d::Desc{
          .dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst)),
          .src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src)),
          .src_idx = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(sidx)),
          .dst_idx = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(didx)),
          .flag = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(flag)),
          .rows = static_cast<uint64_t>(rows),
          .row_bytes = static_cast<uint64_t>(rb),
      };
    };
    d::Params params{};
    params.d[0] = mk(dst0, src0, sidx0, didx0, flag0, rows0, rb0);
    params.d[1] = mk(dst1, src1, sidx1, didx1, flag1, rows1, rb1);
    params.d[2] = mk(dst2, src2, sidx2, didx2, flag2, rows2, rb2);
    params.n = static_cast<uint32_t>(n);
    params.epoch = static_cast<uint32_t>(epoch);
    params.timeout_ns = static_cast<uint64_t>(timeout_ns);
    params.status = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(status_ptr));
    params.tag = static_cast<uint32_t>(tag);
    LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(d::pull_kernel, params);
  }

  static void signal(TensorView anchor, int64_t flag_ptr, int64_t epoch) {
    using namespace host;
    namespace d = device::mla_dedup_pull;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto na = SymbolicSize{"anchor"};
    TensorMatcher({na}).with_dtype<int32_t>().with_device(device).verify(anchor);
    LaunchKernel(1u, 1u, device.unwrap())(
        d::signal_kernel, reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(flag_ptr)), static_cast<uint32_t>(epoch));
  }
};

}  // namespace sglang
