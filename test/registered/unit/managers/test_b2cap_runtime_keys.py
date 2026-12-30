"""b2cap-1 (campaign): set_internal_state keys for the PD decode admission cap
(decode_admit_cap, decode_admit_max_wait_ms, decode_admit_guard_every), the
internal-state readback, and the decode-step histogram hook in
get_next_disagg_decode_batch_to_run. Host-side only: nothing recaptures."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.disaggregation.admit_cap import DecodeAdmitCap
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler as scheduler_mod
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestB2capRuntimeKeys(CustomTestCase):
    def setUp(self):
        self._mode = DisaggregationMode.DECODE
        self._patch = mock.patch.object(
            scheduler_mod, "current_disaggregation_mode", lambda: self._mode
        )
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        rc.reset_context()

    def _controller(self, *, cap=None):
        rc.reset_context()
        rc.publish(ServerArgs(model_path="dummy"), role="test")
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_running_requests = 16
        scheduler.running_batch = SimpleNamespace(batch_is_full=False)
        scheduler.is_fully_idle = lambda: False  # keys work while requests run
        scheduler.tp_worker = SimpleNamespace(hicache_layer_transfer_counter=None)
        scheduler.attn_tp_cpu_group = None
        scheduler.attn_cp_cpu_group = None
        scheduler.disagg_decode_admit_cap = cap
        self.scheduler = scheduler
        return SchedulerInternalStateController(scheduler, record_step_time=False)

    def _set(self, controller, **kw):
        return controller.set_internal_state(SetInternalStateReq(server_args=kw)).updated

    def test_keys_build_a_live_cap_on_a_server_started_without_one(self):
        c = self._controller()
        self.assertTrue(self._set(c, decode_admit_cap=1, decode_admit_max_wait_ms=5000))
        cap = self.scheduler.disagg_decode_admit_cap
        self.assertIsInstance(cap, DecodeAdmitCap)
        self.assertEqual((cap.k, cap.max_wait_s, cap.guard_every), (1, 5.0, 1))
        self.assertTrue(self._set(c, decode_admit_guard_every=8))
        self.assertEqual(cap.guard_every, 8)
        self.assertTrue(self._set(c, decode_admit_max_wait_ms=-1))
        self.assertTrue(math.isinf(cap.max_wait_s))
        self.assertTrue(self._set(c, decode_admit_cap=0))
        self.assertIs(self.scheduler.disagg_decode_admit_cap, cap)  # kept, off
        self.assertEqual(cap.k, 0)
        # Order inside one request does not matter.
        self.assertTrue(self._set(c, decode_admit_max_wait_ms=250.0, decode_admit_cap=2))
        self.assertEqual((cap.k, cap.max_wait_s), (2, 0.25))

    def test_keys_update_a_boot_cap_in_place(self):
        boot = DecodeAdmitCap(k=1, max_wait_s=math.inf, sync_groups=[], log_stats=False)
        c = self._controller(cap=boot)
        self.assertTrue(self._set(c, decode_admit_max_wait_ms=5000))
        self.assertIs(self.scheduler.disagg_decode_admit_cap, boot)
        self.assertEqual(boot.max_wait_s, 5.0)

    def test_rejections(self):
        c = self._controller()
        for key, bad in (
            ("decode_admit_cap", -1),
            ("decode_admit_cap", 17),
            ("decode_admit_cap", 1.5),
            ("decode_admit_cap", True),
            ("decode_admit_cap", "1"),
            ("decode_admit_max_wait_ms", -2),
            ("decode_admit_max_wait_ms", None),
            ("decode_admit_guard_every", 0),
            ("decode_admit_guard_every", 2.5),
        ):
            self.assertFalse(self._set(c, **{key: bad}), (key, bad))
        self.assertIsNone(self.scheduler.disagg_decode_admit_cap)
        # A rejected key in a request applies none of its keys.
        self.assertFalse(self._set(c, decode_admit_cap=1, decode_admit_guard_every=0))
        self.assertIsNone(self.scheduler.disagg_decode_admit_cap)
        with mock.patch.object(rc, "is_control_broadcast_local", lambda: True):
            self.assertFalse(self._set(self._controller(), decode_admit_cap=1))
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.NULL):
            self._mode = mode
            self.assertFalse(self._set(self._controller(), decode_admit_cap=1), mode)
        self._mode = DisaggregationMode.DECODE

    def test_readback(self):
        c = self._controller()
        state = {}
        c._add_decode_admit_cap(state)
        self.assertNotIn("decode_admit_cap", state)  # default path: no object
        self.assertTrue(self._set(c, decode_admit_cap=1))
        self.scheduler.disagg_decode_admit_cap.on_step(2)
        c._add_decode_admit_cap(state)
        self.assertEqual(state["decode_admit_cap"]["k"], 1)
        self.assertEqual(state["decode_admit_cap"]["steps_by_bs"], {"2": 1})


class TestStepHistogramHook(CustomTestCase):
    def _select(self, cap, running_reqs):
        batch = SimpleNamespace(
            reqs=running_reqs,
            is_empty=lambda: not running_reqs,
            batch_size=lambda: len(running_reqs),
        )
        scheduler = SimpleNamespace(
            get_new_prebuilt_batch=lambda running_batch: None,
            _try_update_running_batch=lambda running_batch: running_batch,
            dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b),
            disagg_decode_admit_cap=cap,
        )
        with mock.patch(
            "sglang.srt.disaggregation.decode.set_schedule_time_batch", lambda b: None
        ):
            fn = SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run
            fn = getattr(fn, "__wrapped__", fn)
            return fn(scheduler, batch)

    def test_counts_steps_only_with_a_cap_object(self):
        plan = self._select(None, ["r0", "r1"])  # default path
        self.assertEqual(plan.batch_to_run.batch_size(), 2)
        cap = DecodeAdmitCap(k=0, max_wait_s=math.inf, sync_groups=[], log_stats=False)
        self._select(cap, ["r0", "r1"])
        self._select(cap, ["r0"])
        self._select(cap, [])
        self.assertEqual(cap.summary()["steps_by_bs"], {"1": 1, "2": 1})


if __name__ == "__main__":
    unittest.main()
