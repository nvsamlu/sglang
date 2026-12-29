#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/fusion.cuh>
#include <sgl_kernel/distributed/push/kernel.cuh>
#include <sgl_kernel/distributed/push/prologue/finalize.cuh>

#include <tvm/ffi/optional.h>

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <unordered_set>

namespace sglang::host::distributed::push {

using namespace sglang::device::distributed::push;

// Shared-memory carveout of the push AR kernels. SGLANG_PUSH_AR_SMEM_CARVEOUT unset or empty: stock (the attribute is
// never touched). Otherwise its integer value (-1 = cudaSharedmemCarveoutDefault, 0..100 percent, 100 = MaxShared) is
// set once per kernel instantiation at its first host launch (eager warmup, before CUDA-graph capture). MaxShared
// keeps the hop's SMs in the max-smem configuration, so the smem-heavy dependent CTAs that follow the hop on those SMs
// launch without a carveout change. Bitwise (launch attribute only). hop-1, TP8 K3 B3: -0.03 ms/step (2k ctx, T=0)
// and -0.10 ms/step (140k ctx, T=1).
inline int push_ar_smem_carveout() {
  static const int value = [] {
    const char* s = std::getenv("SGLANG_PUSH_AR_SMEM_CARVEOUT");
    if (s == nullptr || *s == '\0') return INT_MIN;
    return static_cast<int>(std::strtol(s, nullptr, 10));
  }();
  return value;
}

template <typename K>
inline void push_ar_apply_smem_carveout(K kernel) {
  const int value = push_ar_smem_carveout();
  if (value == INT_MIN) return;
  static std::unordered_set<const void*> done;  // per kernel instantiation (one process = one device)
  const auto key = reinterpret_cast<const void*>(kernel);
  if (!done.insert(key).second) return;
  CHECK_CUDA(::cudaFuncSetAttribute(key, cudaFuncAttributePreferredSharedMemoryCarveout, value));
  // engine-3 (campaign): one line per kernel instantiation so server logs prove the carveout engaged.
  std::fprintf(stderr, "[push AR] SGLANG_PUSH_AR_SMEM_CARVEOUT=%d set on push kernel #%zu\n", value, done.size());
}

// Early tail of the 1-shot kernels (see PushParams::early_tail): SGLANG_PUSH_AR_EARLY_TAIL, default 0. Read at every
// host launch (as tested in-server: a toggle takes effect at the next (re)capture). Bit-identical outputs (only the
// slot reset and the epoch commit move).
inline uint32_t push_ar_early_tail() {
  const char* s = std::getenv("SGLANG_PUSH_AR_EARLY_TAIL");
  return (s != nullptr && *s != '\0' && std::strtol(s, nullptr, 10) != 0) ? 1u : 0u;
}

// Trigger point of the 1-shot kernels compiled with TRIGGER_AFTER_PUSH (see PushParams::late_trigger; egranr-1
// RSflag): SGLANG_PUSH_AR_LATE_TRIGGER, a bit mask, default 0. Late (after the poll): bit 1 for kernels that push (MoE
// finalize hop1, residual-norm ARs), bit 2 for PRE_PUSHED kernels (hop2 after o_proj). Early (at entry): bit 4 /
// bit 8 for the same two classes; early wins over late. Read at every host launch (a CUDA graph keeps the value of its
// capture; the push_ar_late_trigger set_internal_state key recaptures). Bit-identical outputs.
inline uint32_t push_ar_late_trigger(bool pre_pushed) {
  const char* s = std::getenv("SGLANG_PUSH_AR_LATE_TRIGGER");
  if (s == nullptr || *s == '\0') return 0u;
  const long v = std::strtol(s, nullptr, 10);
  if ((v & (pre_pushed ? 8L : 4L)) != 0) return 2u;
  return (v & (pre_pushed ? 2L : 1L)) != 0 ? 1u : 0u;
}

// How an entry compiles its 1-shot kernel: bit flags, or-ed into the `kFlags` template argument.
enum LaunchFlags : uint32_t {
  EMPTY_FLAG = 0,
  // Release the dependent grid right after the push (Kimi K3); otherwise after the epilogue.
  TRIGGER_AFTER_PUSH = 1,
  // The entry's rows fit one wave: `__launch_bounds__(N, 1)` frees the registers ptxas needs to keep every gather of
  // the prologue in flight; entries that run several waves keep the default, which packs more CTAs per SM.
  ONE_WAVE = 2,
  // Push with one multicast store to the plane's multicast VA instead of one unicast store per rank (the host picks
  // this instantiation when the plane has a multicast VA).
  MULTICAST = 4,
  // A producer kernel (fp8_block_gemv_push 1-shot, or mxfp8_small_m_gemm_push 1-shot/2-shot) already pushed this
  // rank's partial into this epoch's slots: the kernel only polls, reduces and runs the epilogue.
  PRE_PUSHED = 8,
  // Skip the initial PDLWaitPrimary before reading PushEpoch (deferred into FinalizeSum for non-pre-pushed MoE, or
  // omitted for PRE_PUSHED where Lamport polling synchronizes with the producer). Callers must guarantee no preceding
  // AR on the plane is still in flight and, with PRE_PUSHED, keep producer input buffers alive past the consumer's
  // output allocations/launch so allocator reuse cannot overwrite live producer reads under PDL overlap.
  PREFETCH_METADATA = 16,
};

// Geometry, workspace and launch of the 1-shot kernel, or with `kTwoShot` the 2-shot kernel (which honors
// `PRE_PUSHED` and `PREFETCH_METADATA` while fixing multicast=false, trigger-after-push=false and occupancy=0),
// for one (world size, hidden, cluster size, PDL).
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTwoShot>
struct PushLauncher {
  static constexpr bool kPdl = kUsePDL;
  static constexpr bool kTwoShotMode = kTwoShot;

  template <uint32_t kFlags, Prologue PrologueT, Epilogue EpilogueT>
  static void launch(
      CommunicatorRef comm,
      CallShape& shape,
      const typename PrologueT::Params& prologue,
      const typename EpilogueT::Params& epilogue) {
    using Tile = RowTile<kHiddenSize, kClusterSize>;
    const auto& plane = comm.get()->get_push_obj();
    const int64_t num_tokens = shape.get_num_tokens();
    const int64_t nbytes = num_tokens * kHiddenSize * static_cast<int64_t>(sizeof(bf16_t));
    CHECK_HOST(num_tokens > 0);
    CHECK_HOST(plane.world_size == kWorldSize) << plane.world_size << " != " << kWorldSize;
    CHECK_HOST(nbytes <= plane.slot_bytes) << nbytes << " > " << plane.slot_bytes;
    const auto params = PushParams<kWorldSize, PrologueT, EpilogueT>{
        .prologue = prologue,
        .epilogue = epilogue,
        .ws = plane.get_workspace<kWorldSize>(nbytes),
        .rank = plane.rank,
        .early_tail = push_ar_early_tail(),
        .late_trigger = push_ar_late_trigger((kFlags & PRE_PUSHED) != 0),
    };
    const auto grid = dim3(static_cast<uint32_t>(num_tokens), kClusterSize);
    const auto device = shape.get_device();
    const auto launch = [&](auto kernel) {
      push_ar_apply_smem_carveout(kernel);
      LaunchKernel(grid, Tile::kNumThreads, device).enable_pdl(kUsePDL)(kernel, params);
    };
    constexpr bool kPrefetchMetadata = kFlags & PREFETCH_METADATA;
    constexpr bool kPrePushed = kFlags & PRE_PUSHED;
    if constexpr (kTwoShot) {
      constexpr auto kernel = fused_all_reduce_2shot<
          kWorldSize,
          kHiddenSize,
          kClusterSize,
          kUsePDL,
          /*kTriggerAfterPush=*/false,
          /*kMulticast=*/false,
          /*kOccupancy=*/0,
          PrologueT,
          EpilogueT,
          kPrefetchMetadata,
          kPrePushed>;
      launch(kernel);
    } else {
      constexpr bool kTriggerAfterPush = kFlags & TRIGGER_AFTER_PUSH;
      constexpr bool kMulticast = kFlags & MULTICAST;
      constexpr uint32_t kOccupancy = kFlags & ONE_WAVE ? 1 : 0;
      constexpr auto kernel = fused_all_reduce_1shot<
          kWorldSize,
          kHiddenSize,
          kClusterSize,
          kUsePDL,
          kTriggerAfterPush,
          kMulticast,
          kPrePushed,
          kOccupancy,
          PrologueT,
          EpilogueT,
          kPrefetchMetadata>;
      launch(kernel);
    }
  }

  // As `launch`, with `MULTICAST` or-ed into `kFlags` when the plane has a multicast VA (1-shot only).
  template <uint32_t kFlags, Prologue PrologueT, Epilogue EpilogueT>
  static void launch_multicast_if_available(
      CommunicatorRef comm,
      CallShape& shape,
      const typename PrologueT::Params& prologue,
      const typename EpilogueT::Params& epilogue) {
    static_assert(!kTwoShot, "the 2-shot kernel pushes unicast only");
    static_assert(!(kFlags & MULTICAST), "do not pass multicast flag to this function");
    if (comm.get()->get_push_obj().mc_workspace != nullptr) {
      launch<kFlags | MULTICAST, PrologueT, EpilogueT>(comm, shape, prologue, epilogue);
    } else {
      launch<kFlags, PrologueT, EpilogueT>(comm, shape, prologue, epilogue);
    }
  }
};

// The finalize prologue with `shared_output` added (ADD, when given) or without (NONE).
template <typename Launcher, uint32_t kFlags, uint32_t kHiddenSize, uint32_t kTopK, typename WeightT, Epilogue Epi>
void launch_finalize(
    CommunicatorRef comm,
    CallShape& shape,
    TensorView gemm2_out,
    TensorView expanded_idx_to_permuted_idx,
    TensorView expert_weights,
    Optional<TensorView> shared_output,
    const typename Epi::Params& epi,
    bool prefetch_metadata = false) {
  using Mode = SharedExpertMode;
  auto invoke = [&]<uint32_t kF, typename Pro>(const typename Pro::Params& pro) {
    if constexpr (!Launcher::kTwoShotMode) {
      Launcher::template launch_multicast_if_available<kF, Pro, Epi>(comm, shape, pro, epi);
    } else {
      Launcher::template launch<kF, Pro, Epi>(comm, shape, pro, epi);
    }
  };
  auto dispatch = [&]<uint32_t kF, bool kWaitMeta>() {
    if (shared_output.has_value()) {
      using Pro = FinalizeSum<kHiddenSize, kTopK, WeightT, Mode::ADD, kWaitMeta>;
      const auto pro =
          Pro::make_params(shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, shared_output, {});
      invoke.template operator()<kF, Pro>(pro);
    } else {
      using Pro = FinalizeSum<kHiddenSize, kTopK, WeightT, Mode::NONE, kWaitMeta>;
      const auto pro = Pro::make_params(shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, {}, {});
      invoke.template operator()<kF, Pro>(pro);
    }
  };
  if (prefetch_metadata) {
    dispatch.template operator()<kFlags | PREFETCH_METADATA, Launcher::kPdl>();
  } else {
    dispatch.template operator()<kFlags, false>();
  }
}

}  // namespace sglang::host::distributed::push
