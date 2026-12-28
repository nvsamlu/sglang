"""GLM-Loop's default DSA prefill backend: prims_ts on SM103 when each rank runs >= 64
heads, counting heads over the attention-TP width tp / attn_dp / attn_cp (prefill CP
gives every rank all heads of its rows)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.arg_groups.model_overrides import glm_loop as glm_loop_module

SM103 = SimpleNamespace(is_sm100=True, device_sm=103, is_cuda=True, is_sm90=False)
SM100 = SimpleNamespace(is_sm100=True, device_sm=100, is_cuda=True, is_sm90=False)
TEXT = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64, num_attention_heads=64)


def _cfg(tp=4, attn_dp=1, cp=False, attn_cp=1, **kw):
    base = dict(
        tp_size=tp,
        attn_dp_size=attn_dp,
        enable_prefill_cp=cp,
        attn_cp_size=attn_cp,
        enable_unified_memory=False,
        enable_hisparse=False,
        disaggregation_mode="null",
        dsa_decode_backend=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class TestGlmLoopPrefillBackend(unittest.TestCase):
    def _pick(self, cfg, platform=SM103, kv="fp8_e4m3"):
        with patch.object(glm_loop_module, "get_platform", return_value=platform), patch.object(
            glm_loop_module, "_prims_ts_available", return_value=True
        ):
            return glm_loop_module._use_sm103_h64_prims_ts_prefill(
                cfg, TEXT, kv_cache_dtype=kv
            )

    def test_tp_only_is_16_or_8_heads(self):
        self.assertFalse(self._pick(_cfg(tp=4)))
        self.assertFalse(self._pick(_cfg(tp=8)))

    def test_attention_dp_is_64_heads(self):
        self.assertTrue(self._pick(_cfg(tp=4, attn_dp=4)))
        self.assertTrue(self._pick(_cfg(tp=8, attn_dp=8)))

    def test_prefill_cp_counts_attn_cp(self):
        # TP4 + CP4: attention-TP width 1, 64 heads per rank.
        self.assertTrue(self._pick(_cfg(tp=4, cp=True, attn_cp=4)))
        self.assertTrue(self._pick(_cfg(tp=8, cp=True, attn_cp=8)))
        # TP4 + CP2: attention-TP 2, 32 heads.
        self.assertFalse(self._pick(_cfg(tp=4, cp=True, attn_cp=2)))
        # TP8 + CP4: attention-TP 2, 32 heads.
        self.assertFalse(self._pick(_cfg(tp=8, cp=True, attn_cp=4)))

    def test_attn_cp_ignored_without_prefill_cp(self):
        self.assertFalse(self._pick(_cfg(tp=4, cp=False, attn_cp=4)))

    def test_other_gates_unchanged(self):
        cp4 = dict(tp=4, cp=True, attn_cp=4)
        self.assertFalse(self._pick(_cfg(**cp4), platform=SM100))
        self.assertFalse(self._pick(_cfg(**cp4), kv="bfloat16"))
        self.assertFalse(self._pick(_cfg(disaggregation_mode="decode", **cp4)))
        self.assertFalse(self._pick(_cfg(enable_hisparse=True, **cp4)))
        self.assertFalse(self._pick(_cfg(dsa_decode_backend="flashmla_sparse", **cp4)))
        self.assertFalse(self._pick(_cfg(tp=4, cp=True, attn_cp=3)))


if __name__ == "__main__":
    unittest.main()
