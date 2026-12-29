// Plain push all-reduce (mtpk-2, campaign): `out = allreduce(partial)`, 1-shot, the plain Load prologue and the plain
// Store epilogue. The reduce is the push kernels' fp32 rank-order chain (acc = v0, then + v1 ... + v{W-1}) rounded to
// bf16, i.e. the same association as FlashInfer's MNNVL two-shot reduce at world sizes <= 16, so the result is
// bitwise to it except for the sign of an exact-zero sum (the push plane marks +0 partials as -0).
#include <sgl_kernel/distributed/push/epilogue/store.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::push {

template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL>
void all_reduce_store(CommunicatorRef comm, TensorView out, TensorView partial) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
  using Pro = Load;
  using Epi = Store<kHiddenSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, out);
  if (shape.get_num_tokens() * kClusterSize <= 96) {
    Launcher::template launch_multicast_if_available<ONE_WAVE | TRIGGER_AFTER_PUSH, Pro, Epi>(comm, shape, pro, epi);
    return;
  }
  Launcher::template launch_multicast_if_available<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
}

}  // namespace sglang::host::distributed::push
