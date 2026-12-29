"""SGLANG_DP_BUDGET_INFLIGHT (default off): DPBudget counts the requests the controller sent to a rank that the rank's
last load snapshot has not received yet (dispatched - received) on top of running + waiting, and breaks ties from a
rotating start rank. Stock: a snapshot overwrites every placement since it was taken, and ties go to the lowest rank,
so a burst between two snapshots stacks on the low ranks (DEP32: a 32-request burst landed on 17 of 32 ranks)."""

import unittest

import msgspec.structs

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.data_parallel_controller import DPBudget, LoadBalanceMethod
from sglang.srt.managers.load_snapshot import LoadSnapshot

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

TR = LoadBalanceMethod.TOTAL_REQUESTS


def _load(rank, running, received, ts):
    return msgspec.structs.replace(
        LoadSnapshot(dp_rank=rank),
        timestamp=ts,
        num_running_reqs=running,
        num_waiting_reqs=0,
        total_dpc_received_reqs=received,
    )


def _budget(on, n):
    with envs.SGLANG_DP_BUDGET_INFLIGHT.override(on):
        return DPBudget(num_dp_ranks=n)


def _send(budget, method=TR):
    rank = budget.dispatch(method)
    budget.note_sent(rank)
    return rank


class TestInflight(CustomTestCase):
    def test_burst_across_a_stale_snapshot_spreads(self):
        # 8 ranks, idle. 8 requests; a refresh lands mid-burst with snapshots taken before any request arrived.
        for on, want_max in ((False, 2), (True, 1)):
            budget = _budget(on, 8)
            budget.update_budget([_load(r, 0, 0, 1.0) for r in range(8)])
            picks = [_send(budget) for _ in range(4)]
            budget.update_budget([_load(r, 0, 0, 2.0) for r in range(8)])  # stale: nothing received yet
            picks += [_send(budget) for _ in range(4)]
            per_rank = [picks.count(r) for r in range(8)]
            self.assertEqual(max(per_rank), want_max, (on, per_rank))

    def test_received_requests_are_not_double_counted(self):
        budget = _budget(True, 2)
        budget.update_budget([_load(0, 0, 0, 1.0), _load(1, 0, 0, 1.0)])
        self.assertEqual(_send(budget), 0)
        # rank 0 received it and runs it: running 1 + (dispatched 1 - received 1) = 1
        budget.update_budget([_load(0, 1, 1, 2.0), _load(1, 0, 0, 2.0)])
        self.assertEqual(budget.total_requests, [1, 0])
        # the next request goes to rank 1; a snapshot taken before rank 1 received it (its received count is cumulative
        # and still 0) keeps it as in flight: running 0 + (dispatched 1 - received 0) = 1
        self.assertEqual(_send(budget), 1)
        budget.update_budget([_load(0, 1, 1, 3.0), _load(1, 0, 0, 3.0)])
        self.assertEqual(budget.total_requests, [1, 1])
        # rank 1 received it and runs it: still 1, not 2
        budget.update_budget([_load(0, 1, 1, 4.0), _load(1, 1, 1, 4.0)])
        self.assertEqual(budget.total_requests, [1, 1])

    def test_restarted_rank_resets_its_inflight(self):
        budget = _budget(True, 2)
        budget.update_budget([_load(0, 0, 5, 1.0), _load(1, 0, 5, 1.0)])
        budget.dispatched = [7, 5]
        budget.update_budget([_load(0, 0, 0, 2.0), _load(1, 0, 5, 2.0)])  # rank 0 counter went back to 0
        self.assertEqual(budget.total_requests, [0, 0])
        self.assertEqual(budget.dispatched[0], 0)

    def test_ties_rotate(self):
        budget = _budget(True, 4)
        budget.update_budget([_load(r, 0, 0, 1.0) for r in range(4)])
        self.assertEqual([_send(budget) for _ in range(6)], [0, 1, 2, 3, 0, 1])
        # tokens method: ties on (tokens, requests) rotate too
        budget = _budget(True, 4)
        budget.update_budget([_load(r, 0, 0, 1.0) for r in range(4)])
        self.assertEqual(
            [_send(budget, LoadBalanceMethod.TOTAL_TOKENS) for _ in range(4)], [0, 1, 2, 3]
        )

    def test_off_is_stock(self):
        budget = _budget(False, 4)
        budget.update_budget([_load(r, 1 if r == 0 else 0, 0, 1.0) for r in range(4)])
        self.assertEqual(budget.dispatch(TR), 1)  # lowest-index rank among the least loaded
        budget.note_sent(1)
        self.assertEqual(budget.dispatched, [0, 0, 0, 0])  # nothing tracked when off
        budget.update_budget([_load(r, 1 if r == 0 else 0, 0, 2.0) for r in range(4)])
        self.assertEqual(budget.total_requests, [1, 0, 0, 0])  # the snapshot overwrites the +1


if __name__ == "__main__":
    unittest.main()
