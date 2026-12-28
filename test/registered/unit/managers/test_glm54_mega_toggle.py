"""CPU checks of the GLM-5.4 mega-unit measurement switch (set_internal_state
glm54_mega "FRONT,BACK"): idle only, sets both env flags, recaptures the target's
decode / verify graphs once, rejects malformed values."""

import os
import unittest
from types import SimpleNamespace

from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_ENVS = ("SGLANG_GLM54_MEGA_FRONT", "SGLANG_GLM54_MEGA_BACK")


class _Scheduler:
    def __init__(self, idle=True):
        self.idle = idle
        self.waits = 0
        self.recaptures = 0
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(recapture_decode_cuda_graph=self._recapture)
        )

    def _recapture(self):
        self.recaptures += 1

    def is_fully_idle(self, **kw):
        return self.idle

    def wait_for_launched_forward(self):
        self.waits += 1


class TestGlm54MegaToggle(CustomTestCase):
    def setUp(self):
        saved = {k: os.environ.get(k) for k in _ENVS}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        self.addCleanup(restore)
        for k in _ENVS:
            os.environ.pop(k, None)

    def _set(self, scheduler, value):
        controller = SchedulerInternalStateController(scheduler, record_step_time=False)
        return controller.set_internal_state(
            SetInternalStateReq(server_args={"glm54_mega": value})
        ).updated

    def test_flip_and_back(self):
        scheduler = _Scheduler()
        self.assertTrue(self._set(scheduler, "1,2"))
        self.assertEqual(int(os.environ["SGLANG_GLM54_MEGA_FRONT"]), 1)
        self.assertEqual(int(os.environ["SGLANG_GLM54_MEGA_BACK"]), 2)
        self.assertEqual((scheduler.waits, scheduler.recaptures), (1, 1))
        self.assertTrue(self._set(scheduler, "0,0"))
        self.assertEqual(int(os.environ["SGLANG_GLM54_MEGA_FRONT"]), 0)
        self.assertEqual(int(os.environ["SGLANG_GLM54_MEGA_BACK"]), 0)
        self.assertEqual(scheduler.recaptures, 2)

    def test_rejected_while_busy(self):
        scheduler = _Scheduler(idle=False)
        self.assertFalse(self._set(scheduler, "1,2"))
        self.assertEqual(scheduler.recaptures, 0)
        self.assertNotIn("SGLANG_GLM54_MEGA_FRONT", os.environ)

    def test_rejected_values(self):
        scheduler = _Scheduler()
        for value in ("1", "2,0", "1,3", "a,b", 1, "1,2,0"):
            with self.subTest(value=value):
                self.assertFalse(self._set(scheduler, value))
        self.assertEqual(scheduler.recaptures, 0)


if __name__ == "__main__":
    unittest.main()
