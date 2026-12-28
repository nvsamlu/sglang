"""DP decode balance switches (both default off): SGLANG_DP_BALANCE_KV_HEADROOM_FRAC in
DPBudget.dispatch, and SGLANG_DECODE_IGNORE_ROUTED_DP_RANK in the controller's
total_requests / total_tokens schedulers. Only queue state and prompt length are read."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec.structs

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
)
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.managers.utils import HEALTH_CHECK_RID_PREFIX

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _load(rank, running, tokens, capacity, ts=1.0):
    return msgspec.structs.replace(
        LoadSnapshot(dp_rank=rank),
        timestamp=ts,
        num_running_reqs=running,
        num_waiting_reqs=0,
        num_total_tokens=tokens,
        max_total_num_tokens=capacity,
    )


def _budget(frac, loads):
    with envs.SGLANG_DP_BALANCE_KV_HEADROOM_FRAC.override(frac):
        budget = DPBudget(num_dp_ranks=len(loads))
    budget.update_budget(loads)
    return budget


class TestKVHeadroom(CustomTestCase):
    LOADS = [
        _load(0, 1, 900, 1000),
        _load(1, 3, 100, 1000),
        _load(2, 2, 100, 1000),
        _load(3, 2, 100, 1000),
    ]

    def test_off_is_stock(self):
        budget = _budget(-1.0, self.LOADS)
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS, 50), 0)

    def test_skips_ranks_past_the_headroom(self):
        budget = _budget(0.1, self.LOADS)
        # rank 0: 900 + 50 > 0.9 * 1000 -> skipped; fewest requests among the rest
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS, 50), 2)
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS, 50), 3)
        self.assertEqual(budget.total_tokens[2], 150)
        self.assertEqual(budget.total_requests[2], 3)

    def test_all_full_takes_fewest_kv_tokens(self):
        budget = _budget(0.1, [_load(0, 1, 950, 1000), _load(1, 5, 920, 1000)])
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS, 100), 1)

    def test_unknown_capacity_counts_as_room(self):
        budget = _budget(0.1, [_load(0, 4, 0, 0), _load(1, 1, 990, 1000)])
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS, 100), 0)

    def test_total_tokens_with_headroom(self):
        budget = _budget(
            0.1, [_load(0, 1, 10, 1000), _load(1, 1, 20, 1000), _load(2, 1, 5, 100)]
        )
        # rank 2 would reach 95 > 0.9 * 100
        self.assertEqual(budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 90), 0)


def _controller(ignore):
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(2)]
    ctl.max_dp_size = 2
    ctl.launch_dp_size = 2
    ctl.dp_active = [True, True]
    ctl.status = [True, True]
    ctl._active_workers = [0, 1]
    ctl._active_count_cache = 2
    ctl._draining_slots = set()
    ctl.load_balance_method = LoadBalanceMethod.TOTAL_REQUESTS
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=2)
    ctl._ignore_routed_dp_rank = ignore
    return ctl


def _req(routed, rid="USER"):
    return SimpleNamespace(
        rid=rid, routed_dp_rank=routed, input_ids=[0] * 8, input_embeds=None
    )


class TestIgnoreRoutedRank(CustomTestCase):
    def test_off_keeps_the_routed_rank(self):
        req = _req(1)
        _controller(False)._maybe_drop_routed_dp_rank(req)
        self.assertEqual(req.routed_dp_rank, 1)

    def test_on_drops_the_routed_rank(self):
        req = _req(1)
        _controller(True)._maybe_drop_routed_dp_rank(req)
        self.assertIsNone(req.routed_dp_rank)

    def test_health_checks_keep_their_rank(self):
        req = _req(1, rid=HEALTH_CHECK_RID_PREFIX + "x")
        _controller(True)._maybe_drop_routed_dp_rank(req)
        self.assertEqual(req.routed_dp_rank, 1)

    def test_prompt_length_estimate(self):
        self.assertEqual(DataParallelController._estimated_prompt_tokens(_req(None)), 8)
        self.assertEqual(
            DataParallelController._estimated_prompt_tokens(
                SimpleNamespace(input_ids=None, input_embeds=[[0.0]] * 3)
            ),
            3,
        )


if __name__ == "__main__":
    unittest.main()
