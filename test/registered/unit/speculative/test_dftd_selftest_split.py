"""dftd SELFTEST counters (measurement only): the LM-head counts split into this rank's
live rows and its graph padding rows, with the NaN count of either path, per forward mode
key, and the live count a graph runner notes before a replay (an idle DP rank: none)."""

import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import dftd_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

KEY = "lm.test_split"


class TestDftdSelftestSplit(CustomTestCase):
    def setUp(self):
        self._old_flags = dftd_flags.get()
        self._old_state = dict(dftd_flags._selftest)
        self._old_live = dict(dftd_flags._selftest_live)
        dftd_flags._selftest.clear()
        dftd_flags._selftest_live.clear()

    def tearDown(self):
        dftd_flags.set_flags(self._old_flags)
        dftd_flags._selftest.clear()
        dftd_flags._selftest.update(self._old_state)
        dftd_flags._selftest_live.clear()
        dftd_flags._selftest_live.update(self._old_live)

    def _pair(self):
        # 4 rows x 3: row 0 live with a -0.0 / +0.0 (bit-only) mismatch, row 1 live NaN on
        # both paths with different payloads (bit-only), rows 2-3 padding: row 2 a value
        # mismatch, row 3 NaN on the fast path only.
        # built as int32 bit patterns, so the NaN payloads survive
        fast = torch.zeros(4, 3, dtype=torch.int32)
        stock = torch.zeros(4, 3, dtype=torch.int32)
        fast[0, 0] = -(2**31)  # -0.0
        fast[1, 1] = 0x7FC00001  # NaN, payload 1
        stock[1, 1] = 0x7FC00002  # NaN, payload 2
        fast[2, 2] = 0x3F800000  # 1.0
        fast[3, 0] = 0x7FC00000  # NaN
        fast, stock = fast.view(torch.float32), stock.view(torch.float32)
        self.assertTrue(math.isnan(float(fast[1, 1])) and math.isnan(float(stock[1, 1])))
        return fast, stock

    def test_split_live_vs_pad(self):
        fast, stock = self._pair()
        dftd_flags.selftest_accumulate(fast, stock, key=KEY, live_rows=2)
        rep = dftd_flags._report_one(dftd_flags._selftest[KEY], reset=True)
        self.assertEqual(rep["calls"], 1)
        self.assertEqual(rep["bit_mismatch"], 4)
        self.assertEqual(rep["value_mismatch"], 2)
        self.assertEqual(rep["split_calls"], 1)
        self.assertEqual(
            rep["live"],
            {"rows": 2, "bit_mismatch": 2, "value_mismatch": 0, "nan_fast": 1, "nan_stock": 1},
        )
        self.assertEqual(
            rep["pad"],
            {"rows": 2, "bit_mismatch": 2, "value_mismatch": 2, "nan_fast": 1, "nan_stock": 0},
        )
        # reset
        rep = dftd_flags._report_one(dftd_flags._selftest[KEY], reset=True)
        self.assertEqual(rep["calls"], 0)
        self.assertNotIn("live", rep)

    def test_device_scalar_live_rows(self):
        fast, stock = self._pair()
        live = torch.tensor(1, dtype=torch.int64)
        dftd_flags.selftest_accumulate(fast, stock, key=KEY, live_rows=live)
        rep = dftd_flags._report_one(dftd_flags._selftest[KEY], reset=True)
        self.assertEqual(rep["live"]["rows"], 1)
        self.assertEqual(rep["pad"]["rows"], 3)
        self.assertEqual(rep["live"]["bit_mismatch"], 1)

    def test_no_live_rows_keeps_old_report(self):
        fast, stock = self._pair()
        dftd_flags.selftest_accumulate(fast, stock, key=KEY)
        rep = dftd_flags._report_one(dftd_flags._selftest[KEY], reset=True)
        self.assertEqual(
            set(rep),
            {"calls", "bit_mismatch", "value_mismatch", "max_abs_diff", "max_abs_ref"},
        )
        self.assertEqual(rep["bit_mismatch"], 4)

    def test_note_replay(self):
        cpu = torch.device("cpu")
        verify = dftd_flags.selftest_live_buf(cpu, "lm.target_verify")
        decode = dftd_flags.selftest_live_buf(cpu, "lm.decode")
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        dftd_flags.set_flags(0)
        dftd_flags.selftest_note_replay(fb, 3, 8)
        self.assertEqual(verify.tolist(), [1, 1])  # SELFTEST off: untouched
        dftd_flags.set_flags(dftd_flags.LMHEAD | dftd_flags.SELFTEST)
        dftd_flags.selftest_note_replay(fb, 3, 8)
        self.assertEqual(verify.tolist(), [3, 8])
        self.assertEqual(decode.tolist(), [1, 1])  # another graph kind's: untouched
        self.assertEqual(int((verify[0] * 16) // verify[1]), 6)  # 16 rows, 2 per request
        # an idle DP rank replaying the draft decode graph: every row is padding; the
        # runner's capture mode picks the buffer
        idle = SimpleNamespace(
            forward_mode=ForwardMode.IDLE, _original_forward_mode=ForwardMode.IDLE
        )
        dftd_flags.selftest_note_replay(idle, 3, 8, ForwardMode.DECODE)
        self.assertEqual(decode.tolist(), [0, 8])
        self.assertEqual(verify.tolist(), [3, 8])

    def test_mode_keys(self):
        self.assertEqual(dftd_flags.selftest_mode_key(ForwardMode.TARGET_VERIFY), "lm.target_verify")
        self.assertEqual(dftd_flags.selftest_mode_key(ForwardMode.DECODE), "lm.decode")
        self.assertEqual(
            dftd_flags.selftest_mode_key(ForwardMode.DRAFT_EXTEND_V2), "lm.draft_extend_v2"
        )
        self.assertEqual(dftd_flags.selftest_mode_key(ForwardMode.EXTEND), "lm.other")
        self.assertEqual(dftd_flags.selftest_mode_key(None), "lm.other")

    def test_report_skips_unused_mode_keys(self):
        fast, stock = self._pair()
        for k in ("lm",) + dftd_flags.SELFTEST_MODE_KEYS:
            dftd_flags.selftest_state(torch.device("cpu"), k)
        dftd_flags.selftest_accumulate(fast, stock, live_rows=2)
        dftd_flags.selftest_accumulate(fast, stock, key="lm.target_verify", live_rows=2)
        rep = dftd_flags.selftest_report(reset=True)
        self.assertEqual(rep["calls"], 1)
        self.assertIn("lm.target_verify", rep)
        self.assertNotIn("lm.decode", rep)
        self.assertEqual(rep["lm.target_verify"]["pad"]["nan_fast"], 1)


if __name__ == "__main__":
    unittest.main()
