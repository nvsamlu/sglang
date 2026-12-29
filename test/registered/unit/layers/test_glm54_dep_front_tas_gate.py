"""depfront-2 gated TAS (engine-4 v7.6k): glm54_dep_front.norm_trigger_at_start, the row gate of the DEP front's
trigger-at-start input norm. Off unless SGLANG_GLM54_DEP_FRONT >= 1 and SGLANG_GLM54_DEP_FRONT_TAS=1, only in
capture, only for SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS (default 16) <= rows <= 32; batch rows only."""

import os
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.kernel_plugins.nvidia import glm54_dep_front as df

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS = (1, 7, 8, 15, 16, 24, 32, 33, 64)


class TestGlm54DepFrontTasGate(CustomTestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {})
        self._env.start()
        for name in (
            "SGLANG_GLM54_DEP_FRONT",
            "SGLANG_GLM54_DEP_FRONT_TAS",
            "SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS",
        ):
            os.environ.pop(name, None)
        self._cap = mock.patch.object(df, "_in_capture_mode", lambda: True)
        self._cap.start()
        df.tas_rows.clear()

    def tearDown(self):
        self._cap.stop()
        self._env.stop()

    def _on(self):
        return [r for r in ROWS if df.norm_trigger_at_start(r)]

    def test_default_off(self):
        self.assertEqual(self._on(), [])
        os.environ["SGLANG_GLM54_DEP_FRONT"] = "1"
        self.assertEqual(self._on(), [])  # TAS unset = stock (norm triggers at its end)
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS"] = "1"
        os.environ["SGLANG_GLM54_DEP_FRONT"] = "0"
        self.assertEqual(self._on(), [])  # no front, no TAS
        self.assertEqual(df.tas_rows, set())

    def test_gate_default_16(self):
        os.environ["SGLANG_GLM54_DEP_FRONT"] = "1"
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS"] = "1"
        self.assertEqual(self._on(), [16, 24, 32])
        self.assertEqual(df.tas_rows, {16, 24, 32})

    def test_gate_min_rows(self):
        os.environ["SGLANG_GLM54_DEP_FRONT"] = "1"
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS"] = "1"
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS"] = "1"
        self.assertEqual(self._on(), [1, 7, 8, 15, 16, 24, 32])  # the v7.6j TAS=1 behaviour
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS"] = "0"
        self.assertEqual(self._on(), [1, 7, 8, 15, 16, 24, 32])  # 0 reads as 1
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS"] = "24"
        self.assertEqual(self._on(), [24, 32])

    def test_eager_never(self):
        os.environ["SGLANG_GLM54_DEP_FRONT"] = "1"
        os.environ["SGLANG_GLM54_DEP_FRONT_TAS"] = "1"
        with mock.patch.object(df, "_in_capture_mode", lambda: False):
            self.assertEqual(self._on(), [])


if __name__ == "__main__":
    unittest.main()
