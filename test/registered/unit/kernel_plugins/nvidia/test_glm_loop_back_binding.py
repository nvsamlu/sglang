"""CPU checks of the GLM-5.4 back-unit binding (SGLANG_GLM54_MEGA_BACK): which decode
calls it takes, and the W_UV fold handshake with forward_absorb_core (offer -> split
decode writes the MXFP8 input -> take), with the kernel faked."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import glm_loop_back_binding as bb
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class _FakeKernel:
    def __init__(self):
        self.calls = []

    @staticmethod
    def scale_rows(rows, cols=2048):
        return ((rows + 127) // 128) * 512 * ((cols // 32 + 3) // 4)

    def decode(self, q, kv, indices, seq_lens, sm_scale, **kw):
        self.calls.append(dict(kw, kv_shape=tuple(kv.shape)))
        if kw.get("mx_out") is not None and not kw.get("bf16_out", True):
            return None
        return torch.full((q.shape[0], q.shape[1], 512), 2.0, dtype=torch.bfloat16)


def _inputs(rows=4, heads=8, dual=False):
    q_all = torch.zeros(rows, heads, 576, dtype=torch.bfloat16)
    kv = torch.zeros(1000, 576, dtype=torch.float8_e4m3fn)
    idx = torch.zeros(rows, 2048, dtype=torch.int32)
    out = dict(
        layer=SimpleNamespace(tp_q_head_num=heads, layer_id=3),
        q=q_all[:, :, :512],
        q_rope=q_all[:, :, 512:],
        kv_a=kv,
        idx_a=idx,
        kv_b=None,
        idx_b=None,
        sm_scale=0.1,
    )
    if dual:
        out["kv_b"] = torch.zeros(300, 576, dtype=torch.float8_e4m3fn)
        out["idx_b"] = torch.zeros(rows, 128, dtype=torch.int32)
    return out


class TestGlmLoopBackBinding(CustomTestCase):
    def setUp(self):
        self.kernel = _FakeKernel()
        self.patches = [
            patch.object(bb, "_back_attn", return_value=self.kernel),
            patch.object(bb, "_in_capture_mode", return_value=True),
            patch.object(bb, "_capturing", return_value=False),
        ]
        for p in self.patches:
            p.start()
        bb._seq_lens.clear()
        bb._scales.clear()
        bb.take_fold()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        bb.take_fold()

    def test_off_by_default(self):
        with envs.SGLANG_GLM54_MEGA_BACK.override(0):
            self.assertIsNone(bb.decode(**_inputs()))
        self.assertEqual(self.kernel.calls, [])

    def test_attention_only(self):
        with envs.SGLANG_GLM54_MEGA_BACK.override(1):
            bb.request_fold(torch.zeros(8, 256, 512, dtype=torch.bfloat16))
            out = bb.decode(**_inputs(dual=True))
        self.assertEqual(tuple(out.shape), (4, 8, 512))
        self.assertTrue(bool((out == 2.0).all()))
        self.assertIsNone(self.kernel.calls[0].get("vb_proj"))
        self.assertIsNotNone(self.kernel.calls[0]["kv_b"])
        self.assertIsNone(bb.take_fold())  # mode 1 never folds

    def test_fold_handshake(self):
        vb = torch.zeros(8, 256, 512, dtype=torch.bfloat16)
        with envs.SGLANG_GLM54_MEGA_BACK.override(2):
            bb.request_fold(vb)
            out = bb.decode(**_inputs(rows=3))
            folded = bb.take_fold()
            self.assertIsNone(bb.take_fold())  # taken once
        self.assertEqual(tuple(out.shape), (3, 8, 512))  # placeholder
        call = self.kernel.calls[0]
        self.assertIs(call["vb_proj"], vb)
        self.assertFalse(call["bf16_out"])
        self.assertEqual(tuple(folded.data.shape), (3, 2048))
        self.assertEqual(folded.data.dtype, torch.float8_e4m3fn)
        self.assertEqual(folded.scales.numel(), _FakeKernel.scale_rows(3))
        self.assertEqual(int(folded.scales.sum()), 0)  # zeroed scale buffer
        # the scale buffer persists per (device, layer, rows)
        with envs.SGLANG_GLM54_MEGA_BACK.override(2):
            bb.request_fold(vb)
            bb.decode(**_inputs(rows=3))
            self.assertIs(bb.take_fold().scales, folded.scales)

    def test_no_offer_runs_attention_only(self):
        with envs.SGLANG_GLM54_MEGA_BACK.override(2):
            bb.take_fold()
            out = bb.decode(**_inputs())
            self.assertIsNone(bb.take_fold())
        self.assertEqual(tuple(out.shape), (4, 8, 512))

    def test_static_pool_rows(self):
        # A static MLA pool hands out [slots, 1, 576]: the same rows, slot id = row id.
        inputs = _inputs(dual=True)
        inputs["kv_a"] = torch.zeros(1000, 1, 576, dtype=torch.float8_e4m3fn)
        inputs["kv_b"] = torch.zeros(300, 1, 576, dtype=torch.float8_e4m3fn)
        with envs.SGLANG_GLM54_MEGA_BACK.override(1):
            out = bb.decode(**inputs)
        self.assertEqual(tuple(out.shape), (4, 8, 512))
        self.assertEqual(self.kernel.calls[0]["kv_shape"], (1000, 576))
        self.assertEqual(tuple(self.kernel.calls[0]["kv_b"].shape), (300, 576))

    def test_declines_are_logged_once(self):
        bb._declined.clear()
        strided = torch.zeros(1000, 2, 576, dtype=torch.float8_e4m3fn)[:, :1]
        with envs.SGLANG_GLM54_MEGA_BACK.override(1), self.assertLogs(
            bb.logger, level="INFO"
        ) as logs:
            self.assertIsNone(bb.decode(**_inputs(rows=8)))
            self.assertIsNone(bb.decode(**_inputs(rows=8)))
            self.assertIsNone(bb.decode(**dict(_inputs(), kv_a=strided)))
            self.assertIsNone(bb.decode(**_inputs(heads=16)))
        text = "\n".join(logs.output)
        self.assertEqual(text.count("8 rows (serves 1-7)"), 1)
        self.assertIn("Top-K bank KV (1000, 1, 576)", text)
        self.assertIn("16 query heads per rank", text)
        self.assertEqual(self.kernel.calls, [])

    def test_eager_steps_stay_stock_silently(self):
        bb._declined.clear()
        with envs.SGLANG_GLM54_MEGA_BACK.override(1), patch.object(
            bb, "_in_capture_mode", return_value=False
        ):
            self.assertIsNone(bb.decode(**_inputs(rows=8)))
        self.assertEqual(bb._declined, set())
        self.assertEqual(self.kernel.calls, [])

    def test_bad_offer_is_dropped(self):
        with envs.SGLANG_GLM54_MEGA_BACK.override(2):
            bb.request_fold(torch.zeros(8, 512, 256, dtype=torch.bfloat16))
            bb.decode(**_inputs())
            self.assertIsNone(bb.take_fold())

    def test_declined_steps(self):
        with envs.SGLANG_GLM54_MEGA_BACK.override(1):
            self.assertIsNone(bb.decode(**_inputs(rows=8)))  # > 7 rows
            self.assertIsNone(bb.decode(**_inputs(heads=16)))  # TP4
            bad = _inputs()
            bad["q_rope"] = None
            self.assertIsNone(bb.decode(**bad))
            bad = _inputs()
            bad["kv_a"] = torch.zeros(1000, 576, dtype=torch.bfloat16)
            self.assertIsNone(bb.decode(**bad))
            bad = _inputs()
            bad["idx_a"] = torch.zeros(4, 1024, dtype=torch.int32)
            self.assertIsNone(bb.decode(**bad))
            with patch.object(bb, "_in_capture_mode", return_value=False):
                self.assertIsNone(bb.decode(**_inputs()))  # eager
            with patch.object(bb, "_capturing", return_value=True):
                self.assertIsNone(bb.decode(**_inputs()))  # buffers not yet made
        self.assertEqual(self.kernel.calls, [])


if __name__ == "__main__":
    unittest.main()
