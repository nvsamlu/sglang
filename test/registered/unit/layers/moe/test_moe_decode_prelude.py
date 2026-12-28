"""CPU checks of the MoE decode-prelude seam: it applies only to sparse layers in
decode, idle and target-verify steps, the stock seam does nothing, and the GLM-5
decoder layer calls it through the module so a HookRegistry hook reaches it."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe import decode_prelude
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestMoeDecodePrelude(CustomTestCase):
    def test_off_by_default(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with patch.object(decode_prelude, "ENABLED", False):
            self.assertFalse(
                decode_prelude.applies(SimpleNamespace(is_layer_sparse=True), batch)
            )

    @patch.object(decode_prelude, "ENABLED", True)
    def test_applies_only_to_sparse_decode_steps(self):
        sparse = SimpleNamespace(is_layer_sparse=True)
        dense = SimpleNamespace(is_layer_sparse=False)
        for mode, expected in (
            (ForwardMode.DECODE, True),
            (ForwardMode.IDLE, True),
            (ForwardMode.TARGET_VERIFY, True),
            (ForwardMode.EXTEND, False),
        ):
            batch = SimpleNamespace(forward_mode=mode)
            self.assertEqual(decode_prelude.applies(sparse, batch), expected, mode)
            self.assertFalse(decode_prelude.applies(dense, batch))

    def test_stock_seam_is_a_no_op(self):
        h = torch.ones(2, 4)
        self.assertIsNone(decode_prelude.moe_decode_prelude(None, h, None))
        self.assertTrue(torch.equal(h, torch.ones(2, 4)))

    def test_glm5_next_calls_the_seam_through_the_module(self):
        from sglang.srt.models import glm5_next

        source = inspect.getsource(glm5_next.Glm5NextDecoderLayer.forward)
        self.assertIn("decode_prelude.moe_decode_prelude(", source)


if __name__ == "__main__":
    unittest.main()
