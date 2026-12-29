"""SGLANG_DP_BALANCE_CONTEXT=T (default 0, off): under total_requests, DPBudget places a request on the rank where it
raises T * B_max + kvmax least (B_max: most requests on a rank, kvmax: most KV / context tokens on a rank, both counting
requests and input tokens in flight), so requests that tie on count go to the rank with the least context instead of
the next rank in rotation. Input / KV lengths only."""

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
K = 1000


def _load(rank, running, tokens, received, received_tokens, ts):
    return msgspec.structs.replace(
        LoadSnapshot(dp_rank=rank),
        timestamp=ts,
        num_running_reqs=running,
        num_waiting_reqs=0,
        num_total_tokens=tokens,
        total_dpc_received_reqs=received,
        total_dpc_received_tokens=received_tokens,
    )


def _budget(context, n, inflight=True):
    with envs.SGLANG_DP_BALANCE_CONTEXT.override(context), envs.SGLANG_DP_BUDGET_INFLIGHT.override(inflight):
        return DPBudget(num_dp_ranks=n)


def _send(budget, tokens):
    rank = budget.dispatch(TR, estimated_tokens=tokens)
    budget.note_sent(rank, tokens)
    return rank


class TestBalanceContext(CustomTestCase):
    def test_equal_counts_go_to_the_least_context(self):
        loads = [_load(r, 1, t, 1, t, 1.0) for r, t in enumerate((300 * K, 300 * K, 2 * K, 2 * K))]
        counts_only = _budget(0, 4)
        counts_only.update_budget(loads)
        self.assertEqual(_send(counts_only, 100 * K), 0)  # rotation from rank 0
        ctx = _budget(600 * K, 4)
        ctx.update_budget(loads)
        self.assertEqual(_send(ctx, 100 * K), 2)  # kvmax stays 300k
        self.assertEqual(_send(ctx, 100 * K), 3)
        self.assertEqual(ctx.total_tokens, [300 * K, 300 * K, 102 * K, 102 * K])

    def test_fewer_requests_still_win_below_t(self):
        # rank 1 has more context but one request fewer: one more request on rank 0 would cost T = 600k > 200k of context
        ctx = _budget(600 * K, 2)
        ctx.update_budget([_load(0, 2, 20 * K, 2, 20 * K, 1.0), _load(1, 1, 700 * K, 1, 700 * K, 1.0)])
        self.assertEqual(_send(ctx, 200 * K), 1)

    def test_tokens_in_flight_survive_a_stale_snapshot(self):
        ctx = _budget(600 * K, 2)
        idle = lambda ts: [_load(0, 0, 0, 0, 0, ts), _load(1, 0, 0, 0, 0, ts)]
        ctx.update_budget(idle(1.0))
        self.assertEqual(_send(ctx, 500 * K), 0)
        ctx.update_budget(idle(2.0))  # taken before rank 0 received it
        self.assertEqual(ctx.total_tokens, [500 * K, 0])
        self.assertEqual(_send(ctx, 2 * K), 1)
        # both hold one request; the next goes where context is low
        self.assertEqual(_send(ctx, 100 * K), 1)
        # received: the snapshot's own tokens replace the in-flight ones, no double count
        ctx.update_budget([_load(0, 1, 500 * K, 1, 500 * K, 3.0), _load(1, 2, 102 * K, 2, 102 * K, 3.0)])
        self.assertEqual(ctx.total_tokens, [500 * K, 102 * K])
        self.assertEqual(ctx.total_requests, [1, 2])

    def test_off_keeps_inflight_counts_only(self):
        budget = _budget(0, 2)
        budget.update_budget([_load(0, 0, 0, 0, 0, 1.0), _load(1, 0, 0, 0, 0, 1.0)])
        _send(budget, 500 * K)
        budget.update_budget([_load(0, 0, 0, 0, 0, 2.0), _load(1, 0, 0, 0, 0, 2.0)])
        self.assertEqual(budget.total_requests, [1, 0])  # in-flight request counted
        self.assertEqual(budget.total_tokens, [0, 0])  # its tokens are not (v7.5.7 behaviour)

    def test_context_implies_inflight(self):
        budget = _budget(600 * K, 2, inflight=False)
        self.assertTrue(budget.inflight)


if __name__ == "__main__":
    unittest.main()
