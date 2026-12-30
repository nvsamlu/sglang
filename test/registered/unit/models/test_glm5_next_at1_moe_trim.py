"""SGLANG_AT1_MOE_TRIM: the GLM-5.x PD-prefill MoE autotune trim (glm5_next.autotune_prefill_kernels).

_at1_moe_trim applies its bits only to a deferred-finalize MXFP8-decode TRT-LLM MoE on a PD prefill server
(bit 4 lifts the server check); unset it returns 0. _at1_deferred_tune_buckets profiles the deferred key only at
the op's own hybrid buckets above fp8_block_decode_moe.MAX_TOKENS, keeping the op's mapper (same cache keys), and
is a no-op without bit 2.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _module(*, mxfp8_decode=True, sbo=False, quant="Fp8MoEMethod"):
    backend = SimpleNamespace(is_flashinfer_trtllm_mxfp8_decode=lambda: mxfp8_decode)
    quant_method = type(quant, (), {})()
    experts = SimpleNamespace(runner_backend=backend, quant_method=quant_method)
    return SimpleNamespace(experts=experts, _fuse_shared_experts_inside_sbo=sbo)


class TestAt1MoeTrim(CustomTestCase):
    def _trim(self, value, module, tune_deferred=True, mode="prefill"):
        from sglang.srt import runtime_context
        from sglang.srt.environ import envs
        from sglang.srt.models import glm5_next

        disagg = SimpleNamespace(disaggregation_mode=mode)
        with envs.SGLANG_AT1_MOE_TRIM.override(value), mock.patch.object(
            runtime_context, "get_disagg", lambda: disagg
        ):
            return glm5_next._at1_moe_trim(module, tune_deferred)

    def test_default_is_off(self):
        self.assertEqual(self._trim(0, _module()), 0)

    def test_pd_prefill(self):
        self.assertEqual(self._trim(1, _module()), 1)
        self.assertEqual(self._trim(2, _module()), 2)
        self.assertEqual(self._trim(3, _module()), 3)

    def test_not_prefill_server(self):
        self.assertEqual(self._trim(3, _module(), mode="null"), 0)
        self.assertEqual(self._trim(3, _module(), mode="decode"), 0)
        # bit 4: dev servers outside PD prefill; the returned bits never carry it
        self.assertEqual(self._trim(7, _module(), mode="null"), 3)

    def test_guards(self):
        self.assertEqual(self._trim(3, _module(), tune_deferred=False), 0)
        self.assertEqual(self._trim(3, _module(mxfp8_decode=False)), 0)
        self.assertEqual(self._trim(3, _module(sbo=True)), 0)
        self.assertEqual(self._trim(3, _module(quant="KTEPWrapperMethod")), 0)
        self.assertEqual(self._trim(4, _module()), 0)


class TestAt1DeferredTuneBuckets(CustomTestCase):
    def test_buckets(self):
        from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TuningConfig
        from flashinfer.fused_moe.utils import (
            get_hybrid_num_tokens_buckets,
            make_hybrid_bucket_mapper,
        )

        from sglang.kernels.ops.moe import fp8_block_decode_moe
        from sglang.srt.models import glm5_next

        tuner = AutoTuner.get()
        before = tuner._override_tuning_buckets
        for trim in (0, 1):
            with glm5_next._at1_deferred_tune_buckets(16384, trim):
                self.assertEqual(tuner._override_tuning_buckets, before)

        full = get_hybrid_num_tokens_buckets(16384, 1)
        expected = tuple(b for b in full if b > fp8_block_decode_moe.MAX_TOKENS)
        self.assertEqual(fp8_block_decode_moe.MAX_TOKENS, 256)
        self.assertEqual(expected[0], 512)
        self.assertEqual(expected[-1], 16384)
        self.assertEqual(len(full) - len(expected), 9)
        mapper = make_hybrid_bucket_mapper(16384)
        config = TuningConfig(
            dynamic_tensor_specs=(DynamicTensorSpec((0,), (0,), full, mapper),)
        )
        with glm5_next._at1_deferred_tune_buckets(16384, 2):
            self.assertTrue(tuner.is_tuning_mode)
            self.assertEqual(tuner._override_tuning_buckets, expected)
            spec = tuner._apply_tuning_overrides(config).dynamic_tensor_specs[0]
            # the op's own mapper: serving maps M to the same cache keys
            self.assertIs(spec.map_to_tuning_buckets, mapper)
            self.assertEqual(tuple(spec.gen_tuning_buckets), expected)
            # every served M above MAX_TOKENS maps to a tuned bucket
            for m in (257, 300, 512, 513, 2047, 2049, 4097, 8191, 12000, 16384):
                self.assertIn(mapper(m), expected)
        self.assertEqual(tuner._override_tuning_buckets, before)
        # a 3k-token hook (tune_max 4096): the op's buckets for that tune_max
        with glm5_next._at1_deferred_tune_buckets(3000, 2):
            self.assertEqual(
                tuner._override_tuning_buckets,
                tuple(b for b in get_hybrid_num_tokens_buckets(4096, 1) if b > 256),
            )


if __name__ == "__main__":
    unittest.main()
