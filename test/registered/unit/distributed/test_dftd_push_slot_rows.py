"""The dftd LM-head push exchanges (hidden gather, logits A2A) size their push slot for
the per-rank decode batch cap, so every draft step's rows take the push path instead
of NCCL; SGLANG_DFTD_PUSH_SLOT_ROWS overrides it (0: the custom all-reduce slot)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import dftd_a2a
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_RC = "sglang.srt.runtime_context"


def _ctx(max_bs, cap, dp):
    graph = None if max_bs is None else SimpleNamespace(decode=SimpleNamespace(max_bs=max_bs))
    return (
        patch(f"{_RC}.get_exec", return_value=SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=graph))),
        patch(f"{_RC}.get_schedule", return_value=SimpleNamespace(max_running_requests=cap)),
        patch(f"{_RC}.get_parallel", return_value=SimpleNamespace(attn_dp_size=dp)),
    )


class TestDftdPushSlotRows(CustomTestCase):
    def setUp(self):
        dftd_a2a.push_slot_rows.cache_clear()
        self.addCleanup(dftd_a2a.push_slot_rows.cache_clear)

    def _auto(self, max_bs, cap, dp):
        dftd_a2a.push_slot_rows.cache_clear()
        a, b, c = _ctx(max_bs, cap, dp)
        with patch.dict(os.environ, {}, clear=False), a, b, c:
            os.environ.pop("SGLANG_DFTD_PUSH_SLOT_ROWS", None)
            return dftd_a2a.push_slot_rows()

    def test_auto_is_the_per_rank_decode_cap(self):
        # DEP16, 512 requests over 16 attention-DP ranks, graph max batch 32
        self.assertEqual(self._auto(32, 512, 16), 32)
        # a larger graph bucket list is capped by the per-rank request share
        self.assertEqual(self._auto(256, 512, 16), 32)
        self.assertEqual(self._auto(256, 500, 16), 32)  # ceil(500 / 16)
        # no request cap: the graph max batch
        self.assertEqual(self._auto(24, None, 16), 24)
        # no graph config: the request share
        self.assertEqual(self._auto(None, 64, 16), 4)
        self.assertEqual(self._auto(None, None, 16), 0)

    def test_env_overrides(self):
        for value, rows in (("0", 0), ("256", 256)):
            dftd_a2a.push_slot_rows.cache_clear()
            with patch.dict(os.environ, {"SGLANG_DFTD_PUSH_SLOT_ROWS": value}):
                self.assertEqual(dftd_a2a.push_slot_rows(), rows)

    def test_a2a_gather_requests_the_rows(self):
        seen = {}

        def fake_gather_for(group, *, local_width, dtype, slot_rows=0):
            seen.update(local_width=local_width, dtype=dtype, slot_rows=slot_rows)
            return object()

        with patch.dict(os.environ, {"SGLANG_DFTD_PUSH_SLOT_ROWS": "32"}), patch(
            "sglang.srt.distributed.device_communicators.vocab_exchange.vocab_gather_for",
            side_effect=fake_gather_for,
        ):
            # not an NVLinkVocabGather: the A2A keeps NCCL, but the request carried the rows
            self.assertIsNone(dftd_a2a._push_gather(SimpleNamespace(), 9680))
        self.assertEqual(seen, dict(local_width=9680, dtype=torch.bfloat16, slot_rows=32))


if __name__ == "__main__":
    unittest.main()
