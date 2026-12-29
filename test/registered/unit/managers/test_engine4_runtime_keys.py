"""engine-4 (campaign, v7.6k) runtime keys for boot-time envs: moemk_pair_route, push_ar_early_tail, k2b_aux_split
(set the env on this rank + recapture + log an engagement count) and the HiCache L3 keys
hicache_storage_hit_loss_requeries (env read per call) and hicache_exclusive_l3_forget_on_reload (tracker attribute).

The recapture is faked: it runs the real counting paths (push._module, fp8_block_decode_moe_router_k2b with a fake
JIT module, flashinfer_trtllm._moek_c1_fc2_prefetch) as a capture would, so the test checks that the key's env
reaches the code that the C++ launchers' getenv reads in the same process, and that each key's count moves."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ENVS = (
    "SGLANG_MOEMK_PAIR_ROUTE",
    "SGLANG_PUSH_AR_EARLY_TAIL",
    "SGLANG_K2B_AUX_SPLIT",
    "SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES",
    "SGLANG_HICACHE_EXCLUSIVE_L3_FORGET_ON_RELOAD",
)


def _fake_capture():
    """What a decode-graph capture does on these paths: 3 push AR launches, 2 K2b launches, K2b fc2_prefetch
    decisions at 12 and 4 rows."""
    from sglang.kernels.ops.communication.fused_all_reduce import push
    from sglang.kernels.ops.moe import fp8_block_decode_moe as k2b
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

    for _ in range(3):
        push._module("residual_rms_norm", "all_reduce_residual_norm", 16, 6144, 1).run()
    E, H, I, T = 4, 32, 16, 2
    u8 = lambda *s: torch.zeros(*s, dtype=torch.uint8)  # noqa: E731
    for _ in range(2):
        k2b.fp8_block_decode_moe_router_k2b(
            torch.zeros(T, H, dtype=torch.bfloat16),
            torch.zeros(E, H, dtype=torch.bfloat16),
            torch.zeros(E, dtype=torch.float32),
            u8(E, 2 * I, H),
            u8(E, 2 * I, H // 32),
            u8(E, H, I),
            u8(E, H, I // 32),
            u8(2 * I, H),
            u8(2 * I, H // 32),
            u8(H, I),
            u8(H, I // 32),
            top_k=2,
            renormalize=True,
            routed_scaling_factor=1.0,
            apply_scale=False,
        )
    flashinfer_trtllm.mk2_k2b_engaged_calls += 2
    flashinfer_trtllm._moek_c1_fc2_prefetch(intermediate_size=256, num_rows=12)
    flashinfer_trtllm._moek_c1_fc2_prefetch(intermediate_size=256, num_rows=4)


class TestEngine4RuntimeKeys(CustomTestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {})
        self._env.start()
        for name in _ENVS:
            os.environ.pop(name, None)
        from sglang.kernels.ops.communication.fused_all_reduce import push
        from sglang.kernels.ops.moe import fp8_block_decode_moe as k2b

        self._patches = [
            mock.patch.object(
                push, "_load_module", lambda *a: SimpleNamespace(run=lambda *x: None)
            ),
            mock.patch.object(
                k2b,
                "_jit_k2b_module",
                lambda *a: (SimpleNamespace(run_k2b=lambda *x: None), 64),
            ),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._env.stop()
        rc.reset_context()

    def _controller(self, *, idle=True, tree_cache=None):
        rc.reset_context()
        rc.publish(ServerArgs(model_path="dummy"), role="test")
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_running_requests = 8
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.running_batch = SimpleNamespace(batch_is_full=False)
        scheduler.is_fully_idle = lambda: idle
        scheduler.wait_for_launched_forward = lambda: None
        scheduler.draft_worker = None
        self.recaptures = 0

        def recapture():
            self.recaptures += 1
            _fake_capture()

        scheduler.tp_worker = SimpleNamespace(
            hicache_layer_transfer_counter=None,
            model_runner=SimpleNamespace(recapture_decode_cuda_graph=recapture),
        )
        scheduler.tree_cache = tree_cache if tree_cache is not None else SimpleNamespace()
        return SchedulerInternalStateController(scheduler, record_step_time=False)

    def _set(self, controller, **kw):
        return controller.set_internal_state(SetInternalStateReq(server_args=kw)).updated

    def test_push_ar_early_tail_counts_and_env(self):
        from sglang.kernels.ops.communication.fused_all_reduce import push

        c = self._controller()
        self.assertTrue(self._set(c, push_ar_early_tail=1))
        self.assertEqual(os.environ["SGLANG_PUSH_AR_EARLY_TAIL"], "1")
        self.assertEqual(self.recaptures, 1)
        self.assertEqual(push.early_tail_launches, 3)
        self.assertTrue(self._set(c, push_ar_early_tail=0))
        self.assertEqual(os.environ["SGLANG_PUSH_AR_EARLY_TAIL"], "0")
        self.assertEqual(push.early_tail_launches, 0)  # reset by the key; "0" is off for strtol too

    def test_k2b_aux_split_counts_and_env(self):
        from sglang.kernels.ops.moe import fp8_block_decode_moe as k2b

        c = self._controller()
        self.assertTrue(self._set(c, k2b_aux_split=1))
        self.assertEqual(os.environ["SGLANG_K2B_AUX_SPLIT"], "1")
        self.assertEqual(k2b.k2b_aux_split_launches, 2)
        self.assertTrue(self._set(c, k2b_aux_split=0))
        self.assertEqual(k2b.k2b_aux_split_launches, 0)

    def test_moemk_pair_route_counts(self):
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        c = self._controller()
        self.assertTrue(self._set(c, moemk_pair_route=1))
        self.assertEqual(flashinfer_trtllm.moemk_pair_engaged_calls, 1)  # rows 12 only, not 4
        self.assertTrue(self._set(c, moemk_pair_route=0))
        self.assertEqual(flashinfer_trtllm.moemk_pair_engaged_calls, 0)

    def test_c_env_parse_matches_strtol(self):
        from sglang.kernels.ops.communication.fused_all_reduce import push
        from sglang.kernels.ops.moe import fp8_block_decode_moe as k2b

        for value, on in (("", False), ("0", False), ("1", True), (" 2", True), ("1x", True), ("x1", False),
                          ("-1", True), ("+0", False), ("True", False)):
            os.environ["SGLANG_K2B_AUX_SPLIT"] = value
            self.assertEqual(push._c_env_on("SGLANG_K2B_AUX_SPLIT"), on, value)
            self.assertEqual(k2b._c_env_on("SGLANG_K2B_AUX_SPLIT"), on, value)

    def test_recapture_keys_reject(self):
        for key in ("moemk_pair_route", "push_ar_early_tail", "k2b_aux_split"):
            c = self._controller()
            for bad in (True, 2, -1, "1", None):
                self.assertFalse(self._set(c, **{key: bad}), (key, bad))
            self.assertFalse(self._set(self._controller(idle=False), **{key: 1}), key)
            with mock.patch.object(rc, "is_control_broadcast_local", lambda: True):
                self.assertFalse(self._set(self._controller(), **{key: 1}), key)
            self.assertEqual(self.recaptures, 0)
            self.assertNotIn("SGLANG_PUSH_AR_EARLY_TAIL", os.environ)

    def test_hit_loss_requeries(self):
        from sglang.srt.environ import envs

        c = self._controller()
        self.assertTrue(self._set(c, hicache_storage_hit_loss_requeries=2))
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.get(), 2)
        self.assertEqual(self.recaptures, 0)
        for bad in (True, -1, 65, 1.5):
            self.assertFalse(self._set(c, hicache_storage_hit_loss_requeries=bad), bad)
        self.assertFalse(self._set(self._controller(idle=False), hicache_storage_hit_loss_requeries=0))
        self.assertTrue(self._set(c, hicache_storage_hit_loss_requeries=0))
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.get(), 0)

    def test_forget_on_reload(self):
        from sglang.srt.environ import envs

        # no active exclusive L3 tracker -> rejected
        self.assertFalse(self._set(self._controller(), hicache_exclusive_l3_forget_on_reload=1))
        tracker = SimpleNamespace(
            forget_on_reload=False, counters=SimpleNamespace(reload_forgotten_tokens=0)
        )
        tree = SimpleNamespace(_exclusive_l3=tracker)
        c = self._controller(tree_cache=tree)
        self.assertTrue(self._set(c, hicache_exclusive_l3_forget_on_reload=1))
        self.assertIs(tracker.forget_on_reload, True)
        self.assertTrue(envs.SGLANG_HICACHE_EXCLUSIVE_L3_FORGET_ON_RELOAD.get())
        self.assertFalse(self._set(c, hicache_exclusive_l3_forget_on_reload=2))
        self.assertFalse(
            self._set(self._controller(idle=False, tree_cache=tree), hicache_exclusive_l3_forget_on_reload=0)
        )
        self.assertIs(tracker.forget_on_reload, True)
        self.assertTrue(self._set(c, hicache_exclusive_l3_forget_on_reload=0))
        self.assertIs(tracker.forget_on_reload, False)

    def test_exclusive_l3_tracker_reads_the_attribute_per_load_back(self):
        # The key flips the attribute of a live tracker; on_load_back reads it per call.
        from sglang.srt.mem_cache import exclusive_l3

        def stored_then_loaded(tracker, pages, flip_to):
            tracker.on_prefetch_insert(pages)  # read from L3: believed stored
            tracker.forget_on_reload = flip_to  # what the key does on a live tracker
            tracker.on_load_back(pages)
            return tracker.is_stored(pages), tracker.counters.reload_forgotten_tokens

        pages = torch.arange(0, 8, dtype=torch.int64)
        kw = dict(host_tokens=64, page_size=4, watermark=0.5, max_inflight_tokens=64)
        # booted off, flipped on: the load-back forgets the belief and counts it
        stored, forgotten = stored_then_loaded(exclusive_l3.ExclusiveL3Tracker(**kw), pages, True)
        self.assertFalse(stored)
        self.assertEqual(forgotten, 8)
        # booted on, flipped off: the belief is kept, nothing counted
        stored, forgotten = stored_then_loaded(
            exclusive_l3.ExclusiveL3Tracker(forget_on_reload=True, **kw), pages, False
        )
        self.assertTrue(stored)
        self.assertEqual(forgotten, 0)


if __name__ == "__main__":
    unittest.main()
