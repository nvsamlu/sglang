// loadback-1: native (C++) chunk loop for P2PCETransport.broadcast_layer
// (sglang/srt/mem_cache/mla_host_dedup_p2p.py).
//
// Same protocol as the Python loop it replaces: the same chunk geometry
// (rows_per_chunk = slot_bytes / row_bytes), the same per-sender sequence
// numbers and ring slots, the same 64-bit slot headers, the same shared-memory
// sequence table, the same IPC events, and the same CUDA calls on the caller's
// stream in the same order. Only the host enqueue changes: no Python per chunk,
// and the GIL is released for the whole layer.
//
// Gather (sender, layer rows -> ring slot) and scatter (receiver, receive
// buffer -> layer rows) are byte copies of whole rows. Two implementations:
//   * kernel (default when it loads): an embedded-PTX row-copy kernel launched
//     through the driver API (16-byte loads/stores; same bytes, same slots);
//   * aten: at::index_select_out / Tensor::index_copy_, the ops the Python loop
//     runs, called from C++.
// Rows whose size is not a multiple of 16 bytes, or non-contiguous buffers,
// always take the aten ops.
//
// The cudart entry points are passed in as addresses taken from the ctypes
// handle the Python transport already uses, so both paths call the very same
// functions. The driver API is reached through dlopen("libcuda.so.1"). No CUDA
// headers or nvcc are needed to build this file.

#include <torch/extension.h>
#include <pybind11/stl.h>

#include <dlfcn.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

typedef int (*StreamWaitEventFn)(void*, void*, unsigned int);
typedef int (*EventRecordFn)(void*, void*);
typedef int (*MemcpyPeerAsyncFn)(void*, int, const void*, int, size_t, void*);

typedef int (*CuModuleLoadDataFn)(void**, const void*);
typedef int (*CuModuleGetFunctionFn)(void**, void*, const char*);
typedef int (*CuLaunchKernelFn)(void*, unsigned int, unsigned int, unsigned int,
                                unsigned int, unsigned int, unsigned int,
                                unsigned int, void*, void**, void**);
typedef int (*CuCtxGetCurrentFn)(void**);

// dst[e] = src[idx[e / vpr] * vpr + e % vpr]   (gather, scatter == 0)
// dst[idx[e / vpr] * vpr + e % vpr] = src[e]   (scatter != 0)
// in 16-byte units, e < total, grid-stride loop.
const char* kRowCopyPtx = R"PTX(
.version 8.0
.target sm_90
.address_size 64

.visible .entry lb1_rows(
	.param .u64 lb1_rows_param_0,
	.param .u64 lb1_rows_param_1,
	.param .u64 lb1_rows_param_2,
	.param .u32 lb1_rows_param_3,
	.param .u32 lb1_rows_param_4,
	.param .u32 lb1_rows_param_5
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<20>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [lb1_rows_param_0];
	ld.param.u64 	%rd2, [lb1_rows_param_1];
	ld.param.u64 	%rd3, [lb1_rows_param_2];
	ld.param.u32 	%r1, [lb1_rows_param_3];
	ld.param.u32 	%r2, [lb1_rows_param_4];
	ld.param.u32 	%r3, [lb1_rows_param_5];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6;
	mov.u32 	%r8, %nctaid.x;
	mul.lo.u32 	%r9, %r8, %r5;
	setp.ne.u32 	%p1, %r3, 0;
	cvt.u64.u32 	%rd4, %r2;
$L__loop:
	setp.ge.u32 	%p2, %r7, %r1;
	@%p2 bra 	$L__done;
	div.u32 	%r10, %r7, %r2;
	mul.lo.u32 	%r11, %r10, %r2;
	sub.u32 	%r12, %r7, %r11;
	mul.wide.u32 	%rd5, %r10, 8;
	add.u64 	%rd6, %rd3, %rd5;
	ld.global.nc.u64 	%rd7, [%rd6];
	mul.lo.u64 	%rd8, %rd7, %rd4;
	cvt.u64.u32 	%rd9, %r12;
	add.u64 	%rd10, %rd8, %rd9;
	cvt.u64.u32 	%rd11, %r7;
	selp.b64 	%rd12, %rd11, %rd10, %p1;
	selp.b64 	%rd13, %rd10, %rd11, %p1;
	shl.b64 	%rd14, %rd12, 4;
	shl.b64 	%rd15, %rd13, 4;
	add.u64 	%rd16, %rd2, %rd14;
	add.u64 	%rd17, %rd1, %rd15;
	ld.global.v4.u32 	{%r13, %r14, %r15, %r16}, [%rd16];
	st.global.v4.u32 	[%rd17], {%r13, %r14, %r15, %r16};
	add.u32 	%r7, %r7, %r9;
	bra.uni 	$L__loop;
$L__done:
	ret;
}
)PTX";

struct NativeTimeout : public std::runtime_error {
  explicit NativeTimeout(const std::string& msg) : std::runtime_error(msg) {}
};

inline uint64_t pack_slot_header(uint64_t chunk_bytes, int64_t pool_kind,
                                 int64_t logical_layer_id, int64_t chunk_idx,
                                 int64_t batch_epoch) {
  // [batch_epoch:8][pool_kind:2][logical_layer_id:12][chunk_idx:10][chunk_bytes:32]
  return ((static_cast<uint64_t>(batch_epoch) & 0xFFull) << 56) |
         ((static_cast<uint64_t>(pool_kind) & 0x3ull) << 54) |
         ((static_cast<uint64_t>(logical_layer_id) & 0xFFFull) << 42) |
         ((static_cast<uint64_t>(chunk_idx) & 0x3FFull) << 32) |
         (chunk_bytes & 0xFFFFFFFFull);
}

std::string format_slot_header(uint64_t h) {
  static const char* names[4] = {"target_kv", "target_idx", "draft_kv",
                                 "draft_idx"};
  char buf[160];
  std::snprintf(buf, sizeof(buf),
                "epoch=%llu pool=%s layer=%llu chunk=%llu bytes=%llu",
                (unsigned long long)((h >> 56) & 0xFF), names[(h >> 54) & 0x3],
                (unsigned long long)((h >> 42) & 0xFFF),
                (unsigned long long)((h >> 32) & 0x3FF),
                (unsigned long long)(h & 0xFFFFFFFFull));
  return std::string(buf);
}

class NativeP2P {
 public:
  NativeP2P(int64_t rank, int64_t size, int64_t num_slots, int64_t slot_bytes,
            int64_t shm_base, int64_t slot_meta_offset, int64_t abort_offset,
            at::Tensor src_slots, at::Tensor dst_buf,
            std::vector<int64_t> src_ready,
            std::vector<int64_t> remote_dst_done,
            std::vector<int64_t> remote_src_ready,
            std::vector<int64_t> dst_done,
            std::vector<int64_t> remote_src_base,
            std::vector<int64_t> peer_devs, int64_t local_dev,
            double timeout_s, int64_t fn_stream_wait_event,
            int64_t fn_event_record, int64_t fn_memcpy_peer_async,
            bool load_kernel)
      : rank_(rank),
        size_(size),
        num_slots_(num_slots),
        slot_bytes_(slot_bytes),
        shm_base_(static_cast<uintptr_t>(shm_base)),
        slot_meta_offset_(slot_meta_offset),
        abort_offset_(abort_offset),
        src_slots_(std::move(src_slots)),
        dst_buf_(std::move(dst_buf)),
        src_ready_(std::move(src_ready)),
        remote_dst_done_(std::move(remote_dst_done)),
        remote_src_ready_(std::move(remote_src_ready)),
        dst_done_(std::move(dst_done)),
        remote_src_base_(std::move(remote_src_base)),
        peer_devs_(std::move(peer_devs)),
        local_dev_(local_dev),
        timeout_s_(timeout_s),
        stream_wait_event_(reinterpret_cast<StreamWaitEventFn>(
            static_cast<uintptr_t>(fn_stream_wait_event))),
        event_record_(reinterpret_cast<EventRecordFn>(
            static_cast<uintptr_t>(fn_event_record))),
        memcpy_peer_async_(reinterpret_cast<MemcpyPeerAsyncFn>(
            static_cast<uintptr_t>(fn_memcpy_peer_async))) {
    const size_t table = static_cast<size_t>(size_ * num_slots_);
    if (size_ < 2 || num_slots_ < 2 || slot_bytes_ <= 0 || shm_base_ == 0 ||
        static_cast<int64_t>(src_ready_.size()) != num_slots_ ||
        remote_dst_done_.size() != table || remote_src_ready_.size() != table ||
        dst_done_.size() != table ||
        static_cast<int64_t>(remote_src_base_.size()) != size_ ||
        static_cast<int64_t>(peer_devs_.size()) != size_ ||
        stream_wait_event_ == nullptr || event_record_ == nullptr ||
        memcpy_peer_async_ == nullptr) {
      throw std::invalid_argument("lb1 NativeP2P: inconsistent transport state");
    }
    if (src_slots_.dim() != 2 || src_slots_.size(0) != num_slots_ ||
        src_slots_.size(1) != slot_bytes_ || dst_buf_.numel() < slot_bytes_ ||
        src_slots_.scalar_type() != at::kByte ||
        dst_buf_.scalar_type() != at::kByte) {
      throw std::invalid_argument("lb1 NativeP2P: bad ring / receive buffer");
    }
    if (load_kernel) {
      load_row_copy_kernel();  // throws with the reason on failure
      use_kernel_ = true;
    }
  }

  // One layer of one pool kind; returns the sender's next sequence number.
  int64_t bcast(at::Tensor layer_buf, at::Tensor target, int64_t elem_bytes,
                int64_t s, int64_t seq, int64_t stream, int64_t pool_kind,
                int64_t logical_layer_id, int64_t batch_epoch) {
    check_abort();
    const int64_t n = target.size(0);
    if (n == 0) {
      return seq;
    }
    const int64_t rows_per_chunk = slot_bytes_ / elem_bytes;
    if (rows_per_chunk <= 0) {
      throw std::invalid_argument(
          "MLA dedup P2P CE slot_bytes=" + std::to_string(slot_bytes_) +
          " < row size " + std::to_string(elem_bytes) +
          " bytes; increase SGLANG_MLA_DEDUP_P2P_SLOT_MB.");
    }
    if (s < 0 || s >= size_) {
      throw std::invalid_argument("lb1 NativeP2P: bad src_dedup_rank");
    }
    void* cur_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(stream));
    const bool kernel = use_kernel_ && kernel_eligible(layer_buf, target, elem_bytes);
    if (kernel) {
      ++kernel_calls_;
    } else {
      ++aten_calls_;
    }
    const auto dtype = layer_buf.scalar_type();
    std::vector<int64_t> shape(layer_buf.sizes().begin(),
                               layer_buf.sizes().end());
    char* layer_base = static_cast<char*>(layer_buf.data_ptr());
    const int64_t* target_base =
        kernel ? target.data_ptr<int64_t>() : nullptr;

    int64_t chunk_idx = 0;
    for (int64_t start = 0; start < n; start += rows_per_chunk, ++chunk_idx) {
      const int64_t cur = std::min(rows_per_chunk, n - start);
      const int64_t chunk_bytes = cur * elem_bytes;
      const uint64_t expected_hdr = pack_slot_header(
          static_cast<uint64_t>(chunk_bytes), pool_kind, logical_layer_id,
          chunk_idx, batch_epoch);
      const int64_t my_seq = seq;
      seq += 1;
      const int64_t slot = (my_seq - 1) % num_slots_;
      shape[0] = cur;

      if (rank_ == s) {
        try {
          if (my_seq > num_slots_) {
            const int64_t prev = my_seq - num_slots_;
            wait_receivers_enqueued(s, prev);
            for (int64_t peer = 0; peer < size_; ++peer) {
              if (peer == rank_) continue;
              check(stream_wait_event_(cur_stream,
                                       ev(remote_dst_done_[peer * num_slots_ + slot]),
                                       0),
                    "cudaStreamWaitEvent(remote_dst_done peer=" +
                        std::to_string(peer) + ")");
            }
          }
          char* slot_base =
              static_cast<char*>(src_slots_.data_ptr()) + slot * slot_bytes_;
          if (kernel) {
            launch_rows(slot_base, layer_base, target_base + start, cur,
                        elem_bytes, /*scatter=*/false, cur_stream);
          } else {
            at::Tensor idx = target.narrow(0, start, cur);
            at::Tensor slot_rows = src_slots_.select(0, slot)
                                       .narrow(0, 0, chunk_bytes)
                                       .view(dtype)
                                       .view(shape);
            at::index_select_out(slot_rows, layer_buf, 0, idx);
          }
          check(event_record_(ev(src_ready_[slot]), cur_stream),
                "cudaEventRecord(src_ready)");
          store_relaxed(hdr_cell(s, slot), expected_hdr);
          store_release(seq_cell(s, s), static_cast<uint64_t>(my_seq));
          ++chunks_sent_;
        } catch (...) {
          signal_abort();
          throw;
        }
      } else {
        try {
          wait_src_enqueued(s, my_seq);
          const uint64_t sender_hdr = load_acquire(hdr_cell(s, slot));
          if (sender_hdr != expected_hdr) {
            throw std::runtime_error(
                "MLA dedup P2P CE desync on rank=" + std::to_string(rank_) +
                " from sender=" + std::to_string(s) +
                " seq=" + std::to_string(my_seq) +
                " slot=" + std::to_string(slot) + ": sender=(" +
                format_slot_header(sender_hdr) + ") != local=(" +
                format_slot_header(expected_hdr) + ")");
          }
          check(stream_wait_event_(cur_stream,
                                   ev(remote_src_ready_[s * num_slots_ + slot]), 0),
                "cudaStreamWaitEvent(remote_src_ready)");
          void* dst_ptr = dst_buf_.data_ptr();
          const void* src_ptr = reinterpret_cast<const void*>(
              static_cast<uintptr_t>(remote_src_base_[s] + slot * slot_bytes_));
          check(memcpy_peer_async_(dst_ptr, static_cast<int>(local_dev_), src_ptr,
                                   static_cast<int>(peer_devs_[s]),
                                   static_cast<size_t>(chunk_bytes), cur_stream),
                "cudaMemcpyPeerAsync");
          check(event_record_(ev(dst_done_[s * num_slots_ + slot]), cur_stream),
                "cudaEventRecord(dst_done)");
          store_release(seq_cell(s, rank_), static_cast<uint64_t>(my_seq));
          if (kernel) {
            launch_rows(layer_base, dst_ptr, target_base + start, cur, elem_bytes,
                        /*scatter=*/true, cur_stream);
          } else {
            at::Tensor idx = target.narrow(0, start, cur);
            at::Tensor slot_rows =
                dst_buf_.narrow(0, 0, chunk_bytes).view(dtype).view(shape);
            layer_buf.index_copy_(0, idx, slot_rows);
          }
          ++chunks_recv_;
        } catch (...) {
          signal_abort();
          throw;
        }
      }
    }
    return seq;
  }

  // Same-server A/B: switch between the kernel and the aten ops (both bitwise).
  bool set_kernel(bool on) {
    use_kernel_ = on && kernel_ != nullptr;
    return use_kernel_;
  }
  bool kernel_loaded() const { return kernel_ != nullptr; }
  bool kernel_on() const { return use_kernel_; }
  int64_t kernel_calls() const { return kernel_calls_; }
  int64_t aten_calls() const { return aten_calls_; }
  int64_t chunks_sent() const { return chunks_sent_; }
  int64_t chunks_recv() const { return chunks_recv_; }

 private:
  static void* ev(int64_t h) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(h));
  }

  static void check(int err, const std::string& op) {
    if (err != 0) {
      throw std::runtime_error("MLA dedup P2P CE " + op +
                               " failed with cudaError=" + std::to_string(err));
    }
  }

  void load_row_copy_kernel() {
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr) lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (lib == nullptr) throw std::runtime_error("lb1 kernel: dlopen libcuda.so.1 failed");
    auto load = reinterpret_cast<CuModuleLoadDataFn>(dlsym(lib, "cuModuleLoadData"));
    auto get = reinterpret_cast<CuModuleGetFunctionFn>(dlsym(lib, "cuModuleGetFunction"));
    auto launch = reinterpret_cast<CuLaunchKernelFn>(dlsym(lib, "cuLaunchKernel"));
    auto cur = reinterpret_cast<CuCtxGetCurrentFn>(dlsym(lib, "cuCtxGetCurrent"));
    if (load == nullptr || get == nullptr || launch == nullptr || cur == nullptr) {
      throw std::runtime_error("lb1 kernel: driver symbols missing");
    }
    void* ctx = nullptr;
    int r = cur(&ctx);
    if (r != 0 || ctx == nullptr) {
      throw std::runtime_error("lb1 kernel: no current CUDA context (CUresult=" +
                               std::to_string(r) + ")");
    }
    void* mod = nullptr;
    r = load(&mod, kRowCopyPtx);
    if (r != 0 || mod == nullptr) {
      throw std::runtime_error("lb1 kernel: cuModuleLoadData failed (CUresult=" +
                               std::to_string(r) + ")");
    }
    void* fn = nullptr;
    r = get(&fn, mod, "lb1_rows");
    if (r != 0 || fn == nullptr) {
      throw std::runtime_error("lb1 kernel: cuModuleGetFunction failed (CUresult=" +
                               std::to_string(r) + ")");
    }
    kernel_ = fn;
    cu_launch_ = launch;
  }

  bool kernel_eligible(const at::Tensor& layer_buf, const at::Tensor& target,
                       int64_t elem_bytes) const {
    if (kernel_ == nullptr || elem_bytes <= 0 || (elem_bytes % 16) != 0) return false;
    if (!layer_buf.is_cuda() || !layer_buf.is_contiguous() || layer_buf.dim() < 1)
      return false;
    if (layer_buf.size(0) > 0 &&
        (layer_buf.numel() / layer_buf.size(0)) * layer_buf.element_size() !=
            elem_bytes)
      return false;
    if ((reinterpret_cast<uintptr_t>(layer_buf.data_ptr()) & 15u) != 0) return false;
    if (!target.is_cuda() || target.scalar_type() != at::kLong ||
        !target.is_contiguous() || target.dim() != 1)
      return false;
    if ((reinterpret_cast<uintptr_t>(src_slots_.data_ptr()) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(dst_buf_.data_ptr()) & 15u) != 0 ||
        (slot_bytes_ % 16) != 0)
      return false;
    return true;
  }

  void launch_rows(void* dst, const void* src, const int64_t* idx, int64_t rows,
                   int64_t row_bytes, bool scatter, void* stream) {
    const uint64_t vpr = static_cast<uint64_t>(row_bytes / 16);
    const uint64_t total64 = static_cast<uint64_t>(rows) * vpr;
    if (total64 == 0) return;
    if (total64 > 0x7FFFFFFFull || vpr > 0xFFFFFFFFull) {
      throw std::runtime_error("lb1 kernel: chunk too large");
    }
    uint32_t total = static_cast<uint32_t>(total64);
    uint32_t vpr32 = static_cast<uint32_t>(vpr);
    uint32_t sc = scatter ? 1u : 0u;
    uint64_t d = reinterpret_cast<uintptr_t>(dst);
    uint64_t sp = reinterpret_cast<uintptr_t>(src);
    uint64_t ip = reinterpret_cast<uintptr_t>(idx);
    const unsigned int threads = 256;
    const uint64_t want = (total64 + threads - 1) / threads;
    const unsigned int blocks = static_cast<unsigned int>(std::min<uint64_t>(want, 1024));
    void* params[6] = {&d, &sp, &ip, &total, &vpr32, &sc};
    const int r = cu_launch_(kernel_, blocks, 1, 1, threads, 1, 1, 0, stream,
                             params, nullptr);
    if (r != 0) {
      throw std::runtime_error("MLA dedup P2P CE lb1 row-copy launch failed with "
                               "CUresult=" + std::to_string(r));
    }
  }

  uint64_t* seq_cell(int64_t sender, int64_t r) const {
    return reinterpret_cast<uint64_t*>(shm_base_ + (sender * size_ + r) * 64);
  }
  uint64_t* hdr_cell(int64_t sender, int64_t slot) const {
    return reinterpret_cast<uint64_t*>(
        shm_base_ + slot_meta_offset_ + (sender * num_slots_ + slot) * 64);
  }
  uint64_t* abort_cell() const {
    return reinterpret_cast<uint64_t*>(shm_base_ + abort_offset_);
  }

  static uint64_t load_acquire(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static void store_release(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
  }
  static void store_relaxed(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
  }

  void signal_abort() {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n(abort_cell(), 1ull, __ATOMIC_SEQ_CST);
  }

  void check_abort() const {
    if (__atomic_load_n(abort_cell(), __ATOMIC_ACQUIRE) != 0) {
      throw std::runtime_error(
          "MLA dedup P2P CE transport aborted by peer (observed on rank=" +
          std::to_string(rank_) + ")");
    }
  }

  void wait_seq_cell(const uint64_t* cell, int64_t target_seq,
                     const std::string& waiter_desc,
                     const std::string& target_desc) {
    const uint64_t target = static_cast<uint64_t>(target_seq);
    uint64_t spins = 0;
    bool started = false;
    std::chrono::steady_clock::time_point t_start;
    while (load_acquire(cell) < target) {
      if (__atomic_load_n(abort_cell(), __ATOMIC_ACQUIRE) != 0) {
        throw std::runtime_error(
            "MLA dedup P2P CE " + waiter_desc + " aborted while waiting for " +
            target_desc + " enqueue (have=" + std::to_string(load_acquire(cell)) +
            ", need=" + std::to_string(target_seq) + ")");
      }
      ++spins;
      if ((spins & 0xFF) == 0) {
        sched_yield();
        if ((spins & 0x3FFF) == 0) {
          const auto now = std::chrono::steady_clock::now();
          if (!started) {
            started = true;
            t_start = now;
          } else {
            const double elapsed =
                std::chrono::duration<double>(now - t_start).count();
            if (timeout_s_ > 0.0 && elapsed >= timeout_s_) {
              signal_abort();
              char buf[64];
              std::snprintf(buf, sizeof(buf), "%.1f", elapsed);
              throw NativeTimeout(
                  "MLA dedup P2P CE " + waiter_desc + " timed out after " + buf +
                  "s waiting for " + target_desc + " enqueue (have=" +
                  std::to_string(load_acquire(cell)) +
                  ", need=" + std::to_string(target_seq) + ")");
            }
          }
        }
      }
    }
  }

  void wait_receivers_enqueued(int64_t sender, int64_t target_seq) {
    for (int64_t r = 0; r < size_; ++r) {
      if (r == sender) continue;
      wait_seq_cell(seq_cell(sender, r), target_seq,
                    "sender " + std::to_string(sender),
                    "rank " + std::to_string(r));
    }
  }

  void wait_src_enqueued(int64_t sender, int64_t target_seq) {
    wait_seq_cell(seq_cell(sender, sender), target_seq,
                  "rank " + std::to_string(rank_),
                  "sender " + std::to_string(sender));
  }

  const int64_t rank_;
  const int64_t size_;
  const int64_t num_slots_;
  const int64_t slot_bytes_;
  const uintptr_t shm_base_;
  const int64_t slot_meta_offset_;
  const int64_t abort_offset_;
  at::Tensor src_slots_;
  at::Tensor dst_buf_;
  const std::vector<int64_t> src_ready_;
  const std::vector<int64_t> remote_dst_done_;
  const std::vector<int64_t> remote_src_ready_;
  const std::vector<int64_t> dst_done_;
  const std::vector<int64_t> remote_src_base_;
  const std::vector<int64_t> peer_devs_;
  const int64_t local_dev_;
  const double timeout_s_;
  StreamWaitEventFn stream_wait_event_;
  EventRecordFn event_record_;
  MemcpyPeerAsyncFn memcpy_peer_async_;
  void* kernel_ = nullptr;
  CuLaunchKernelFn cu_launch_ = nullptr;
  bool use_kernel_ = false;
  int64_t kernel_calls_ = 0;
  int64_t aten_calls_ = 0;
  int64_t chunks_sent_ = 0;
  int64_t chunks_recv_ = 0;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::register_exception<NativeTimeout>(m, "NativeTimeout", PyExc_TimeoutError);
  py::class_<NativeP2P>(m, "NativeP2P")
      .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                    int64_t, at::Tensor, at::Tensor, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<int64_t>,
                    std::vector<int64_t>, int64_t, double, int64_t, int64_t,
                    int64_t, bool>())
      .def("bcast", &NativeP2P::bcast,
           py::call_guard<py::gil_scoped_release>())
      .def("set_kernel", &NativeP2P::set_kernel)
      .def("kernel_loaded", &NativeP2P::kernel_loaded)
      .def("kernel_on", &NativeP2P::kernel_on)
      .def("kernel_calls", &NativeP2P::kernel_calls)
      .def("aten_calls", &NativeP2P::aten_calls)
      .def("chunks_sent", &NativeP2P::chunks_sent)
      .def("chunks_recv", &NativeP2P::chunks_recv);
}
