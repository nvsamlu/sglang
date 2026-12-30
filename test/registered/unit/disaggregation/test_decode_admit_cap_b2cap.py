"""b2cap-1 (campaign): PD decode admission cap with an age override, as model-18's
b2cap18 desk policy (cap 1; a waiting request joins as an extra running request
once it has waited H seconds since it became decode-ready).

Covers the campaign additions to admit_cap.py and re-proves the PR #54634
behaviour they must keep:
  * identity: with the defaults (guard_every 1) allowance() and its collectives
    match a restatement of the pre-patch algorithm on a randomized fuzz;
  * a simulated decode loop: the cap holds, the age override releases at H
    (worst wait <= H + one step), no starvation, no deadlock when the running
    request finishes, aborted and retracted requests;
  * runtime settings (k = 0 off, max wait, guard cadence) and the counters,
    including the decode-step batch-size histogram (one step = one verify cycle
    under speculative decoding; the cap counts requests, never tokens).
The policy is length-blind: nothing here reads output lengths.
"""

import itertools
import json
import math
import random
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.admit_cap import (
    DecodeAdmitCap,
    maybe_create_decode_admit_cap,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ALL_REDUCE = "sglang.srt.disaggregation.admit_cap.dist.all_reduce"


class _Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _req(rid, *, finished=False, resumed=False):
    state = {"finished": finished}
    req = FakeReq(
        rid=rid,
        finished=lambda: state["finished"],
        retracted_stain=resumed,
        kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
        last_node=None,
        init_next_round_input=lambda tree_cache: None,
    )
    req._state = state
    return req


def _cap(*, k, max_wait_s=math.inf, sync_groups=(), clock=None, guard_every=1):
    return DecodeAdmitCap(
        k=k,
        max_wait_s=max_wait_s,
        sync_groups=list(sync_groups),
        log_stats=False,
        clock=clock or _Clock(),
        guard_every=guard_every,
    )


class _ReferenceCap:
    """The PR #54634 allowance, restated (pre-b2cap semantics)."""

    def __init__(self, *, k, max_wait_s, has_sync):
        self.k, self.max_wait_s, self.has_sync = k, max_wait_s, has_sync
        self.since = {}

    def allowance(self, waiting, running, free_slots, now):
        self.since = {r.rid: self.since.get(r.rid, now) for r in waiting}
        num_running = sum(1 for r in running if not r.finished())
        under = max(0, self.k - num_running)
        if len(waiting) <= under or free_slots <= under:
            return free_slots, False
        extra = 0
        for r in itertools.islice(waiting, under, None):
            if r.rid.startswith(HEALTH_CHECK_RID_PREFIX) or r.retracted_stain:
                extra += 1
            elif now - self.since[r.rid] >= self.max_wait_s:
                extra += 1
            else:
                break
        reduced = self.has_sync and not math.isinf(self.max_wait_s)
        return min(free_slots, under + extra), reduced

    def on_admitted(self, admitted):
        for r in admitted:
            self.since.pop(r.rid, None)


class TestDefaultsMatchPr54634(CustomTestCase):
    def test_randomized_identity_with_reference(self):
        """guard_every 1 (default): same allowance and same collective calls as
        the pre-patch algorithm, over random queues, clocks and running sets."""
        rng = random.Random(54634)
        group = object()
        for k, max_wait_s, sync in itertools.product(
            (1, 2, 3), (math.inf, 0.0, 0.05, 1.0), (False, True)
        ):
            clock = _Clock()
            cap = _cap(
                k=k,
                max_wait_s=max_wait_s,
                sync_groups=[group] if sync else [],
                clock=clock,
            )
            ref = _ReferenceCap(k=k, max_wait_s=max_wait_s, has_sync=sync)
            waiting, running = [], []
            ids = itertools.count()
            for _ in range(400):
                clock.now += rng.choice((0.0, 0.001, 0.007, 0.02, 0.3))
                for _ in range(rng.choice((0, 0, 0, 1, 2))):
                    kind = rng.random()
                    rid = (
                        f"{HEALTH_CHECK_RID_PREFIX}{next(ids)}"
                        if kind < 0.05
                        else f"r{next(ids)}"
                    )
                    waiting.append(_req(rid, resumed=0.05 <= kind < 0.12))
                if waiting and rng.random() < 0.05:  # an abort leaves the queue
                    waiting.pop(rng.randrange(len(waiting)))
                for r in running:
                    if rng.random() < 0.08:
                        r._state["finished"] = True
                free = max(0, 6 - len(running))
                with patch(_ALL_REDUCE) as all_reduce:
                    got = cap.allowance(
                        waiting_queue=waiting, running_reqs=running, free_slots=free
                    )
                    called = all_reduce.called
                want, want_called = ref.allowance(waiting, running, free, clock.now)
                self.assertEqual(got, want, (k, max_wait_s, sync))
                self.assertEqual(called, want_called, (k, max_wait_s, sync))
                admitted = waiting[: min(got, len(waiting))]
                waiting = waiting[len(admitted) :]
                cap.on_admitted(admitted)
                ref.on_admitted(admitted)
                running = [r for r in running if not r.finished()] + admitted


class _Sim:
    """A PD decode scheduler loop at the admission level: one iteration per
    decode step of ``dt`` s; requests arrive (become decode-ready) at given times
    and need a given number of steps. Mirrors _get_new_prebuilt_batch: the cap
    gives the allowance, the first ``allowed`` queue entries join."""

    def __init__(self, cap, clock, *, dt=0.007, max_running=16):
        self.cap, self.clock, self.dt, self.max_running = cap, clock, dt, max_running
        self.waiting, self.running = [], []
        self.ready, self.admit_t, self.end_t, self.steps_left = {}, {}, {}, {}
        self.bs_hist = {}

    def arrive(self, rid, steps, *, resumed=False):
        req = _req(rid, resumed=resumed)
        self.waiting.append(req)
        self.ready[rid] = self.clock.now
        self.steps_left[rid] = steps
        return req

    def step(self):
        free = self.max_running - len(self.running)
        allowed = (
            self.cap.allowance(
                waiting_queue=self.waiting, running_reqs=self.running, free_slots=free
            )
            if self.waiting and free > 0
            else 0
        )
        admitted = self.waiting[: min(allowed, free)]
        self.waiting = self.waiting[len(admitted) :]
        if self.waiting or admitted:
            self.cap.on_admitted(admitted)
        for r in admitted:
            self.admit_t[r.rid] = self.clock.now
        self.running += admitted
        if self.running:
            bs = len(self.running)
            self.cap.on_step(bs)
            self.bs_hist[bs] = self.bs_hist.get(bs, 0) + 1
        self.clock.now += self.dt
        for r in self.running:
            self.steps_left[r.rid] -= 1
            if self.steps_left[r.rid] <= 0:
                r._state["finished"] = True
                self.end_t[r.rid] = self.clock.now
        self.running = [r for r in self.running if not r.finished()]

    def run_until(self, t):
        while self.clock.now < t:
            self.step()

    def wait(self, rid):
        return self.admit_t[rid] - self.ready[rid]


class TestSimulatedDecodeLoop(CustomTestCase):
    DT = 0.007

    def _sim(self, *, k=1, max_wait_s=5.0, guard_every=1, groups=()):
        clock = _Clock()
        cap = _cap(
            k=k,
            max_wait_s=max_wait_s,
            clock=clock,
            guard_every=guard_every,
            sync_groups=groups,
        )
        return _Sim(cap, clock, dt=self.DT), cap

    def test_cap_holds_then_age_override_releases_at_h(self):
        sim, cap = self._sim(max_wait_s=5.0)
        sim.arrive("a", steps=2000)  # 14 s of decode
        sim.run_until(1.0)
        sim.arrive("b", steps=100)
        sim.run_until(5.9)
        self.assertNotIn("b", sim.admit_t)  # held while a runs
        sim.run_until(6.2)
        self.assertIn("b", sim.admit_t)
        self.assertGreaterEqual(sim.wait("b"), 5.0)
        self.assertLessEqual(sim.wait("b"), 5.0 + self.DT + 1e-9)
        s = cap.summary()
        self.assertEqual(s["guard_admitted"], 1)
        self.assertEqual(s["held_admitted"], 1)
        self.assertGreater(s["steps_bs_gt1"], 0)  # b runs beside a after H
        self.assertAlmostEqual(s["wait_ms_max"], sim.wait("b") * 1e3, delta=0.01)

    def test_running_request_finishing_releases_the_held_one_without_guard(self):
        sim, cap = self._sim(max_wait_s=math.inf)
        sim.arrive("a", steps=300)  # ends at 2.1 s
        sim.run_until(1.0)
        sim.arrive("b", steps=50)
        sim.run_until(4.0)
        # Admitted at the first iteration after a finished: no deadlock, and B
        # never ran beside a.
        self.assertAlmostEqual(sim.admit_t["b"], sim.end_t["a"], delta=self.DT + 1e-9)
        self.assertEqual(set(sim.bs_hist), {1})
        self.assertEqual(cap.summary()["guard_admitted"], 0)
        self.assertEqual(cap.summary()["steps_bs_gt1"], 0)

    def test_no_starvation_and_worst_wait_bound_under_random_load(self):
        for guard_every in (1, 4):
            rng = random.Random(7 + guard_every)
            sim, cap = self._sim(max_wait_s=5.0, guard_every=guard_every)
            t, n = 0.0, 0
            arrivals = []
            while t < 300.0:
                t += rng.expovariate(1 / 6.0)
                arrivals.append((t, f"q{n}", rng.randint(50, 1500)))
                n += 1
            for at, rid, steps in arrivals:
                sim.run_until(at)
                sim.arrive(rid, steps)
            sim.run_until(t + 400.0)
            self.assertEqual(len(sim.admit_t), n)  # everyone admitted
            self.assertEqual(len(sim.end_t), n)  # and finished
            worst = max(sim.wait(rid) for _, rid, _ in arrivals)
            self.assertLessEqual(worst, 5.0 + guard_every * self.DT + 1e-6, guard_every)
            # Every multi-request step comes from a guard admission.
            s = cap.summary()
            if s["steps_bs_gt1"]:
                self.assertGreater(s["guard_admitted"], 0)

    def test_strict_cap_without_guard_never_runs_two(self):
        rng = random.Random(3)
        sim, cap = self._sim(max_wait_s=math.inf)
        for i in range(40):
            sim.run_until(i * 2.0)
            sim.arrive(f"q{i}", rng.randint(20, 400))
        sim.run_until(400.0)
        self.assertEqual(set(sim.bs_hist), {1})
        self.assertEqual(len(sim.end_t), 40)

    def test_aborted_held_request_leaves_and_the_next_keeps_its_own_clock(self):
        sim, cap = self._sim(max_wait_s=5.0)
        sim.arrive("a", steps=5000)
        sim.run_until(0.5)
        b = sim.arrive("b", steps=10)
        sim.run_until(1.5)
        sim.arrive("c", steps=10)
        sim.run_until(3.0)
        sim.waiting.remove(b)  # abort while held
        sim.run_until(6.4)
        # c became ready at 1.5 s: not admitted at b's deadline (5.5 s).
        self.assertNotIn("c", sim.admit_t)
        sim.run_until(6.6)
        self.assertIn("c", sim.admit_t)
        self.assertGreaterEqual(sim.wait("c"), 5.0)
        self.assertNotIn("b", cap._waiting_since)

    def test_retracted_request_rejoins_at_once_beside_a_runner(self):
        sim, cap = self._sim(max_wait_s=5.0)
        sim.arrive("a", steps=5000)
        sim.run_until(0.5)
        sim.arrive("b", steps=10)
        sim.arrive("r", steps=20, resumed=True)
        # front_resumed reorders an IndexedReqList; the sim keeps a list, so
        # put the resumed request first as front_resumed does.
        sim.waiting.sort(key=lambda req: not req.retracted_stain)
        sim.step()
        self.assertIn("r", sim.admit_t)
        self.assertNotIn("b", sim.admit_t)

    def test_spec_steps_are_counted_per_cycle_by_request_count(self):
        """Under MTP each scheduler step is one verify cycle with K+1 tokens per
        request; the cap and the histogram count requests, never tokens."""
        sim, cap = self._sim(max_wait_s=0.5)
        sim.arrive("a", steps=400)
        sim.run_until(0.1)
        sim.arrive("b", steps=400)
        sim.run_until(6.0)
        s = cap.summary()
        self.assertEqual(s["steps"], sum(sim.bs_hist.values()))
        self.assertEqual(
            s["steps_by_bs"], {str(bs): n for bs, n in sorted(sim.bs_hist.items())}
        )
        self.assertEqual(s["steps_bs_gt1"], sim.bs_hist.get(2, 0))


class TestRuntimeSettingsAndCounters(CustomTestCase):
    def test_k_zero_is_pass_through_and_tracks_nothing(self):
        clock = _Clock()
        cap = _cap(k=1, max_wait_s=1.0, sync_groups=[object()], clock=clock)
        running, waiting = [_req("r0")], [_req("a"), _req("b")]
        cap.set_k(0)
        with patch(_ALL_REDUCE) as all_reduce:
            self.assertEqual(
                cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5),
                5,
            )
            all_reduce.assert_not_called()
        self.assertEqual(cap._waiting_since, {})
        cap.on_admitted(waiting)
        self.assertEqual(cap.summary()["held_admitted"], 0)
        # Back on: holds again, with a fresh clock for the waiting requests.
        cap.set_k(1)
        with patch(_ALL_REDUCE):
            self.assertEqual(
                cap.allowance(
                    waiting_queue=[_req("c")], running_reqs=running, free_slots=5
                ),
                0,
            )

    def test_max_wait_and_guard_every_setters(self):
        clock = _Clock()
        cap = _cap(k=1, clock=clock)
        running, waiting = [_req("r0")], [_req("a")]
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5), 0
        )
        clock.now = 10.0
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5), 0
        )
        cap.set_max_wait_s(2.0)
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5), 1
        )
        cap.set_guard_every(0)
        self.assertEqual(cap.guard_every, 1)
        cap.set_max_wait_s(math.inf)
        self.assertEqual(cap.summary()["max_wait_ms"], -1.0)

    def _two_ranks(self, *, guard_every, max_wait_s, iters, dt=0.007, b_at=20):
        """Two ranks of one decode engine, each with its own clock, run
        allowance() in lockstep threads; the fake all_reduce MAX-reduces across
        them through a barrier (a rank that skips a collective the other makes
        breaks the barrier). Rank 1 reaches the iteration in which a request is
        first seen 6 ms late (and is on time otherwise), so near a deadline only
        rank 0 sees the request expired. Request a is waiting from iteration 0,
        b arrives at ``b_at``; r0 runs throughout. Returns per-iteration
        ((admitted, reduced, locally expired) for rank 0, ... for rank 1)."""
        group = object()
        clocks = (_Clock(), _Clock())
        caps = [
            _cap(
                k=1,
                max_wait_s=max_wait_s,
                sync_groups=[group],
                clock=c,
                guard_every=guard_every,
            )
            for c in clocks
        ]
        barrier = threading.Barrier(2, timeout=5)
        vals = {}
        local = threading.local()

        def fake_all_reduce(flag, op, group):
            vals[local.rank] = int(flag[0])
            barrier.wait()
            top = max(vals.values())
            barrier.wait()
            flag[0] = top

        waiting = [[_req("a")], [_req("a")]]
        running = [[_req("r0")], [_req("r0")]]
        out = []
        with patch(_ALL_REDUCE, side_effect=fake_all_reduce):
            for it in range(iters):
                if it == b_at:
                    for rank in (0, 1):
                        waiting[rank].append(_req("b"))
                clocks[0].now = it * dt
                late = 0.006 if it in (0, b_at) else 0.0
                clocks[1].now = it * dt + late
                res = [None, None]

                def run(rank):
                    local.rank = rank
                    cap = caps[rank]
                    before = cap.summary()["reductions"]
                    allowed = cap.allowance(
                        waiting_queue=waiting[rank],
                        running_reqs=running[rank],
                        free_slots=5,
                    )
                    head = waiting[rank][0].rid if waiting[rank] else None
                    expired = head is not None and (
                        clocks[rank].now - cap._waiting_since[head] >= max_wait_s
                    )
                    res[rank] = [
                        min(allowed, len(waiting[rank])),
                        cap.summary()["reductions"] > before,
                        expired,
                    ]

                threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertFalse(barrier.broken, it)
                out.append(tuple(tuple(r) for r in res))
                for rank in (0, 1):
                    admitted = waiting[rank][: res[rank][0]]
                    waiting[rank] = waiting[rank][len(admitted) :]
                    caps[rank].on_admitted(admitted)
                    running[rank] = running[rank] + admitted
        return out, caps

    def test_two_ranks_with_skewed_clocks_admit_the_same_requests(self):
        """Near each deadline only rank 0 sees the head expired; the MAX
        reduction admits it on both ranks on the same iteration, for every guard
        cadence, and both ranks make the same collectives."""
        for guard_every in (1, 4):
            out, caps = self._two_ranks(guard_every=guard_every, max_wait_s=0.1, iters=60)
            for it, (r0, r1) in enumerate(out):
                self.assertEqual(r0[:2], r1[:2], (guard_every, it))
            # The skew is real: some iteration has rank 0 expired, rank 1 not.
            self.assertTrue(any(r0[2] and not r1[2] for r0, r1 in out), guard_every)
            admits = [(it, r0[0]) for it, (r0, _) in enumerate(out) if r0[0]]
            # a at 0.105 s (iteration 15) on rank 0, b 15 iterations after 20.
            if guard_every == 1:
                self.assertEqual(admits, [(15, 1), (35, 1)])
            else:
                reduced = [r0[1] for r0, _ in out]
                self.assertEqual(reduced[:8], [True, False, False, False] * 2)
                # Held-iteration ticks 0, 4, 8, ...: a at tick 16 (iteration 16);
                # b's hold ticks resume at 17 (iteration 20), check ticks 20, 24,
                # 28, 32 = iterations 23, 27, 31, 35.
                self.assertEqual(admits, [(16, 1), (35, 1)])
            self.assertEqual(
                caps[0].summary()["reductions"], caps[1].summary()["reductions"]
            )

    def test_guard_every_n_delays_the_override_by_at_most_n_iterations(self):
        for n in (1, 3, 8):
            clock = _Clock()
            cap = _cap(k=1, max_wait_s=0.05, clock=clock, guard_every=n)
            running, waiting = [_req("r0")], [_req("a")]
            it = 0
            while True:
                clock.now = it * 0.007
                if cap.allowance(
                    waiting_queue=waiting, running_reqs=running, free_slots=5
                ):
                    break
                it += 1
            first_expired = math.ceil(0.05 / 0.007 - 1e-9)
            self.assertGreaterEqual(it, first_expired)
            self.assertLess(it, first_expired + n)

    def test_health_and_resumed_pass_between_guard_checks(self):
        clock = _Clock()
        cap = _cap(k=1, max_wait_s=0.0, clock=clock, guard_every=1000)
        running = [_req("r0")]
        cap.allowance(waiting_queue=[_req("x")], running_reqs=running, free_slots=5)
        waiting = [_req(f"{HEALTH_CHECK_RID_PREFIX}1"), _req("y", resumed=True), _req("z")]
        # Tick 1 is not a check tick: health + resumed pass, z (expired) does not.
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5), 2
        )

    def test_summary_is_json_and_counts(self):
        clock = _Clock()
        cap = _cap(k=1, max_wait_s=1.0, clock=clock, sync_groups=[object()])
        running, waiting = [_req("r0")], [_req("a")]
        with patch(_ALL_REDUCE):
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=5)
            clock.now = 1.5
            allowed = cap.allowance(
                waiting_queue=waiting, running_reqs=running, free_slots=5
            )
        self.assertEqual(allowed, 1)
        cap.on_admitted(waiting)
        cap.on_step(2)
        cap.on_step(1)
        s = json.loads(json.dumps(cap.summary()))
        self.assertEqual(s["k"], 1)
        self.assertEqual(s["max_wait_ms"], 1000.0)
        self.assertEqual(s["reductions"], 2)
        self.assertEqual(s["guard_admitted"], 1)
        self.assertEqual(s["held_admitted"], 1)
        self.assertEqual(s["held_iters"], 1)
        self.assertAlmostEqual(s["wait_ms_max"], 1500.0, places=3)
        self.assertEqual(s["steps_by_bs"], {"1": 1, "2": 1})
        self.assertEqual(s["steps_bs_gt1"], 1)

    def test_force_builds_an_off_object(self):
        cap = maybe_create_decode_admit_cap(
            k=0, max_wait_ms=None, sync_groups=[None], log_stats=False, force=True
        )
        self.assertIsNotNone(cap)
        self.assertEqual(cap.k, 0)
        self.assertEqual(cap.guard_every, 1)
        self.assertIsNone(
            maybe_create_decode_admit_cap(
                k=0, max_wait_ms=None, sync_groups=[], log_stats=False
            )
        )
        cap = maybe_create_decode_admit_cap(
            k=1, max_wait_ms=5000, sync_groups=[], log_stats=False, guard_every=8
        )
        self.assertEqual((cap.k, cap.max_wait_s, cap.guard_every), (1, 5.0, 8))


if __name__ == "__main__":
    unittest.main()
