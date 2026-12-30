"""MegaMoE no-fallback frees (FREE_SHARED_ORIG / FREE_FALLBACK_SF): boot row check and engagement-rule lines.

CPU only. The row check reads the scheduler / parallel / spec bags through ``sglang.srt.runtime_context``; those
getters are replaced with plain namespaces. The allocate path is exercised only up to its non-MegaMoE decline.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

import sglang.srt.layers.moe.mega_moe as mm
import sglang.srt.runtime_context as rc
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _bags(monkeypatch, chunk, max_prefill, cp, spec=None, running=0, draft=1):
    sched = SimpleNamespace(
        chunked_prefill_size=chunk, max_prefill_tokens=max_prefill, max_running_requests=running
    )
    monkeypatch.setattr(rc, "get_schedule", lambda: sched)
    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(attn_cp_size=cp))
    monkeypatch.setattr(
        rc,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm=spec, speculative_num_draft_tokens=draft),
    )


def test_row_check_passes_at_cp4_chunk_16k(monkeypatch, caplog):
    _bags(monkeypatch, 16384, 16384, 4, spec="EAGLE", running=32, draft=8)
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(4096):
        with caplog.at_level(logging.INFO, logger=mm.logger.name):
            mm._check_mega_moe_no_fallback_rows()
    assert "worst rows per rank 4096" in caplog.text
    assert "'verify': 256" in caplog.text


@pytest.mark.parametrize(
    "chunk,max_prefill,cp,spec,running,draft",
    [
        (32768, 16384, 4, None, 0, 1),  # prefill 8192 rows per rank
        (16384, 16384, 1, None, 0, 1),  # no CP: 16384 rows on one rank
        (4096, 4096, 4, "EAGLE", 1024, 8),  # verify 8192 rows
        (0, 0, 4, None, 0, 1),  # unbounded prefill
    ],
)
def test_row_check_refuses(monkeypatch, chunk, max_prefill, cp, spec, running, draft):
    _bags(monkeypatch, chunk, max_prefill, cp, spec=spec, running=running, draft=draft)
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(4096):
        with pytest.raises(RuntimeError, match="FREE_SHARED_ORIG / FREE_FALLBACK_SF"):
            mm._check_mega_moe_no_fallback_rows()


def test_note_once_per_reason(monkeypatch, caplog):
    monkeypatch.setattr(mm, "_MEGA_MOE_NOTES_LOGGED", set())
    with caplog.at_level(logging.INFO, logger=mm.logger.name):
        for _ in range(3):
            mm._mega_moe_frees_decline(["FREE_FALLBACK_SF"], "reason a")
        mm._mega_moe_frees_decline(["FREE_FALLBACK_SF"], "reason b")
        mm._mega_moe_frees_decline(["FREE_SHARED_ORIG", "FREE_FALLBACK_SF"], "reason a")
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "MegaMoE FREE_FALLBACK_SF declined (reason a)",
        "MegaMoE FREE_FALLBACK_SF declined (reason b)",
        "MegaMoE FREE_SHARED_ORIG declined (reason a)",
    ]


def test_allocate_declines_without_megamoe(monkeypatch, caplog):
    monkeypatch.setattr(mm, "_MEGA_MOE_NOTES_LOGGED", set())
    monkeypatch.setattr(mm, "get_moe_a2a_backend", lambda: SimpleNamespace(is_megamoe=lambda: False))
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_SHARED_ORIG.override(True), envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_FALLBACK_SF.override(
        True
    ), envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_MEM_CENSUS.override(False):
        with caplog.at_level(logging.INFO, logger=mm.logger.name):
            mm.allocate_mega_moe_buffers(torch.nn.Module())
    lines = [r.getMessage() for r in caplog.records]
    assert "MegaMoE FREE_SHARED_ORIG declined (the MoE a2a backend is not DeepGEMM MegaMoE)" in lines
    assert "MegaMoE FREE_FALLBACK_SF declined (the MoE a2a backend is not DeepGEMM MegaMoE)" in lines


def test_allocate_silent_with_knobs_off(monkeypatch, caplog):
    monkeypatch.setattr(mm, "_MEGA_MOE_NOTES_LOGGED", set())
    monkeypatch.setattr(mm, "get_moe_a2a_backend", lambda: SimpleNamespace(is_megamoe=lambda: False))
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_SHARED_ORIG.override(False), envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_FALLBACK_SF.override(
        False
    ), envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_MEM_CENSUS.override(False):
        with caplog.at_level(logging.INFO, logger=mm.logger.name):
            mm.allocate_mega_moe_buffers(torch.nn.Module())
    assert not [r for r in caplog.records if "declined" in r.getMessage()]


def test_knob_defaults():
    assert envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FAST_MATH.get() is True
    assert envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_SHARED_ORIG.get() is False
    assert envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FREE_FALLBACK_SF.get() is False
    assert envs.SGLANG_OPT_MIN_KV_POOL_TOKENS.get() == 0
