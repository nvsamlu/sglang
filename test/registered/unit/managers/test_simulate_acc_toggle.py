"""CPU checks of the runtime synthetic-acceptance switch (set_internal_state
simulate_acc_len): EAGLE only, idle only, flips spec_utils and the env together,
flushes the prefix cache and restarts the acceptance counters."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler_components import internal_state
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_ENV = "SGLANG_SIMULATE_ACC_LEN"


class _Scheduler:
    def __init__(self, algorithm=SpeculativeAlgorithm.EAGLE, idle=True):
        self.spec_algorithm = algorithm
        self.idle = idle
        self.flushes = 0
        self.metrics_reporter = SimpleNamespace(
            spec_total_num_accept_tokens=30, spec_total_num_forward_ct=10
        )

    def is_fully_idle(self, **kw):
        return self.idle

    def flush_cache(self, *a, **kw):
        self.flushes += 1
        return True


class TestSimulateAccToggle(CustomTestCase):
    def setUp(self):
        saved = (
            os.environ.get(_ENV),
            spec_utils.SIMULATE_ACC_LEN,
            spec_utils.SIMULATE_ACC_TOKEN_MODE,
        )

        def restore():
            env, length, mode = saved
            if env is None:
                os.environ.pop(_ENV, None)
            else:
                os.environ[_ENV] = env
            spec_utils.SIMULATE_ACC_LEN = length
            spec_utils.SIMULATE_ACC_TOKEN_MODE = mode

        self.addCleanup(restore)
        p = patch.object(
            internal_state,
            "get_spec",
            lambda: SimpleNamespace(speculative_eagle_topk=1),
        )
        p.start()
        self.addCleanup(p.stop)
        spec_utils.SIMULATE_ACC_TOKEN_MODE = "real-draft-token"

    def _set(self, scheduler, value):
        controller = SchedulerInternalStateController(scheduler, record_step_time=False)
        return controller.set_internal_state(
            SetInternalStateReq(server_args={"simulate_acc_len": value})
        ).updated

    def test_flip_on_and_off(self):
        scheduler = _Scheduler()
        self.assertTrue(self._set(scheduler, 2.98))
        self.assertEqual(spec_utils.SIMULATE_ACC_LEN, 2.98)
        self.assertEqual(float(os.environ[_ENV]), 2.98)
        self.assertEqual(scheduler.flushes, 1)
        self.assertEqual(scheduler.metrics_reporter.spec_total_num_forward_ct, 0)

        self.assertTrue(self._set(scheduler, 0))
        self.assertEqual(spec_utils.SIMULATE_ACC_LEN, -1.0)
        self.assertEqual(float(os.environ[_ENV]), -1.0)
        self.assertEqual(scheduler.flushes, 2)

    def test_rejected_while_busy(self):
        spec_utils.SIMULATE_ACC_LEN = -1.0
        scheduler = _Scheduler(idle=False)
        self.assertFalse(self._set(scheduler, 2.98))
        self.assertEqual(spec_utils.SIMULATE_ACC_LEN, -1.0)
        self.assertEqual(scheduler.flushes, 0)

    def test_rejected_without_eagle(self):
        spec_utils.SIMULATE_ACC_LEN = -1.0
        for algorithm in (SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DFLASH):
            self.assertFalse(self._set(_Scheduler(algorithm=algorithm), 2.98))
        self.assertEqual(spec_utils.SIMULATE_ACC_LEN, -1.0)

    def test_rejected_with_bad_token_mode(self):
        spec_utils.SIMULATE_ACC_LEN = -1.0
        spec_utils.SIMULATE_ACC_TOKEN_MODE = "bogus"
        self.assertFalse(self._set(_Scheduler(), 2.98))
        self.assertEqual(spec_utils.SIMULATE_ACC_LEN, -1.0)


if __name__ == "__main__":
    unittest.main()
