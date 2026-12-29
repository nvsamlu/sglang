import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import draft_pad_mask

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDraftPadMask(CustomTestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_OPT_DRAFT_MOE_PAD_MASK", None)
            self.assertIsNone(draft_pad_mask.make_draft_pad_mask("cpu"))

    def test_on_needs_ep_masking_and_attn_tp1(self):
        fbi = "sglang.srt.model_executor.forward_batch_info.enable_num_token_non_padded"
        par = "sglang.srt.runtime_context.get_parallel"
        with mock.patch.dict(os.environ, {"SGLANG_OPT_DRAFT_MOE_PAD_MASK": "1"}):
            with mock.patch(fbi, return_value=True), mock.patch(
                par, return_value=SimpleNamespace(attn_tp_size=1)
            ):
                buf = draft_pad_mask.make_draft_pad_mask("cpu")
                self.assertIsNotNone(buf)
                self.assertEqual(tuple(buf.shape), (1,))
                self.assertEqual(str(buf.dtype), "torch.int32")
            with mock.patch(fbi, return_value=True), mock.patch(
                par, return_value=SimpleNamespace(attn_tp_size=2)
            ):
                self.assertIsNone(draft_pad_mask.make_draft_pad_mask("cpu"))
            with mock.patch(fbi, return_value=False), mock.patch(
                par, return_value=SimpleNamespace(attn_tp_size=1)
            ):
                self.assertIsNone(draft_pad_mask.make_draft_pad_mask("cpu"))

    def test_live_rows(self):
        live = draft_pad_mask.draft_live_rows
        fb = SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
        self.assertEqual(live(fb, 16), 16)
        fb = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        self.assertEqual(live(fb, 8), 0)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, _original_forward_mode=ForwardMode.IDLE
        )
        self.assertEqual(live(fb, 2), 0)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertEqual(live(fb, -1), 0)


if __name__ == "__main__":
    unittest.main()
