"""PD decode admission cap with a max-wait guard.

A transferred request normally joins the running decode batch at the next
scheduler iteration whenever fewer than ``max_running_requests`` run. Every
extra co-runner raises the per-token cost of every co-runner, while the time a
request waits before it is admitted is not part of its inter-token latency: its
first token is streamed with its first decode output, after admission.

With ``--disaggregation-decode-admission-cap k`` on a PD decode server:

* a waiting request is admitted at once only while fewer than ``k`` unfinished
  requests run, and never past ``max_running_requests``;
* ``--disaggregation-decode-admission-max-wait-ms W`` admits the queue head
  anyway once it has waited ``W`` ms (unset: no guard);
* health-check requests at the head of the queue are never held;
* a request resumed after a retraction is never held: it has already streamed
  tokens, so a wait would add to its inter-token latency. ``front_resumed``
  moves resumed requests to the head of the queue, ahead of new arrivals.

Every rank of a decode engine must admit the same requests. The queue order and
the running set are the same on all ranks, but the guard's clock is not, so the
number of expired head requests is MAX-reduced over the attention TP and
attention CP CPU groups. That reduction runs only while the cap holds a request
back and a guard is set. Server-arg validation refuses the cap under pipeline
parallelism, where a collective at batch selection could deadlock. It also
refuses decode host receive: there the admission loop skips requests still
restoring from host memory, so the number of queue positions the cap allows
would not match the requests admitted.

Campaign additions (b2cap-1; every default keeps the behaviour above):

* runtime settings (``set_k`` / ``set_max_wait_s`` / ``set_guard_every``, the
  ``decode_admit_*`` set_internal_state keys): ``k = 0`` turns the cap off on a
  live object (``allowance`` then returns the free slots unchanged);
* ``guard_every = N`` (env ``SGLANG_DECODE_ADMIT_GUARD_EVERY``, default 1):
  while the cap holds a request back, the max-wait clock is read and reduced on
  every N-th held iteration only. The held-iteration count is the same on every
  rank (it follows the queue and the running set), so the choice is
  rank-uniform; between checks only health checks and resumed requests pass.
  A held request then waits at most ``max_wait + N`` iterations;
* cumulative counters that are never reset (``summary()``): admissions, held
  admissions and their waits, guard admissions, held iterations, reductions and
  the host time spent in them, and the decode batch size of every decode step
  the scheduler runs while the object exists (``on_step``).

The policy reads only the queue, the running set and request ages: it is
length-blind (no output-length or max_new_tokens knowledge).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.checksum import is_health_check_req

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList

logger = logging.getLogger(__name__)

_STATS_LOG_INTERVAL_S = 30.0
# Arbitrary; a request admitted within this long of first being seen was not held.
_HELD_MIN_WAIT_S = 0.002


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _format_ms(seconds: float) -> str:
    return "inf" if math.isinf(seconds) else f"{seconds * 1e3:g}"


class _AdmitCapTotals:
    """Cumulative counters (never reset), read through ``DecodeAdmitCap.summary``."""

    def __init__(self) -> None:
        self.admitted = 0
        self.held_admitted = 0
        self.guard_admitted = 0
        self.held_iters = 0
        self.guard_checks = 0
        self.reductions = 0
        self.reduce_s = 0.0
        self.reduce_s_max = 0.0
        self.wait_s_sum = 0.0
        self.wait_s_max = 0.0
        # Decode batch size -> decode steps run at that size.
        self.steps_by_bs: Dict[int, int] = {}


class _AdmitCapStats:
    def __init__(self, *, now: float) -> None:
        self.last_log = now
        self._reset()

    def _reset(self) -> None:
        self.admitted = 0
        self.held_admitted = 0
        self.guard_admitted = 0
        self.held_iters = 0
        self.reductions = 0
        self.steps = 0
        self.steps_multi = 0
        self.waits_s: List[float] = []

    def maybe_log(self, *, now: float, k: int, max_wait_s: float, emit: bool) -> None:
        """Every interval, log the stats when ``emit`` is set, then reset them.
        Ranks that do not log still reset, so ``waits_s`` stays bounded."""
        if now - self.last_log < _STATS_LOG_INTERVAL_S:
            return
        self.last_log = now
        if emit and (self.admitted or self.held_iters):
            waits = sorted(self.waits_s)
            logger.info(
                "PD decode admit cap: k=%d max_wait_ms=%s admitted=%d held=%d "
                "guard=%d held_iters=%d reductions=%d wait_ms p50=%.1f p90=%.1f "
                "max=%.1f steps=%d steps_bs_gt1=%d",
                k,
                _format_ms(max_wait_s),
                self.admitted,
                self.held_admitted,
                self.guard_admitted,
                self.held_iters,
                self.reductions,
                _percentile(waits, 0.5) * 1e3,
                _percentile(waits, 0.9) * 1e3,
                (waits[-1] if waits else 0.0) * 1e3,
                self.steps,
                self.steps_multi,
            )
        self._reset()


class DecodeAdmitCap:
    def __init__(
        self,
        *,
        k: int,
        max_wait_s: float,
        sync_groups: Sequence[dist.ProcessGroup],
        log_stats: bool,
        clock: Callable[[], float] = time.monotonic,
        guard_every: int = 1,
    ) -> None:
        self.k = k
        self.max_wait_s = max_wait_s
        self.guard_every = max(1, int(guard_every))
        self._sync_groups = list(sync_groups)
        self._log_stats = log_stats
        self._clock = clock
        self._stats = _AdmitCapStats(now=clock())
        self._totals = _AdmitCapTotals()
        # rid -> time the request was first seen in the waiting queue.
        self._waiting_since: Dict[str, float] = {}
        # Requests the last allowance() let past the cap (guard, health check,
        # or resumed request).
        self._guarded = 0
        # Times allowance() reached the hold branch: rank-uniform, it follows
        # the queue and the running set only. Picks the guard-check iterations.
        self._hold_ticks = 0

    # ------------------------------------------------------- runtime settings

    def set_k(self, k: int) -> None:
        """0 turns the cap off: allowance() returns the free slots unchanged."""
        self.k = max(0, int(k))
        if self.k == 0:
            self._waiting_since = {}

    def set_max_wait_s(self, max_wait_s: float) -> None:
        self.max_wait_s = max_wait_s

    def set_guard_every(self, guard_every: int) -> None:
        self.guard_every = max(1, int(guard_every))

    # ----------------------------------------------------------------- counters

    def on_step(self, batch_size: int) -> None:
        """Count one decode step (one verify cycle under speculative decoding)
        run at ``batch_size`` requests."""
        steps = self._totals.steps_by_bs
        steps[batch_size] = steps.get(batch_size, 0) + 1
        self._stats.steps += 1
        if batch_size > 1:
            self._stats.steps_multi += 1

    def summary(self) -> Dict[str, object]:
        t = self._totals
        steps = sum(t.steps_by_bs.values())
        multi = sum(n for bs, n in t.steps_by_bs.items() if bs > 1)
        return {
            "k": self.k,
            "max_wait_ms": (
                -1.0 if math.isinf(self.max_wait_s) else self.max_wait_s * 1e3
            ),
            "guard_every": self.guard_every,
            "sync_groups": len(self._sync_groups),
            "waiting_tracked": len(self._waiting_since),
            "admitted": t.admitted,
            "held_admitted": t.held_admitted,
            "guard_admitted": t.guard_admitted,
            "held_iters": t.held_iters,
            "guard_checks": t.guard_checks,
            "reductions": t.reductions,
            "reduce_ms_sum": round(t.reduce_s * 1e3, 3),
            "reduce_ms_max": round(t.reduce_s_max * 1e3, 3),
            "wait_ms_sum": round(t.wait_s_sum * 1e3, 3),
            "wait_ms_max": round(t.wait_s_max * 1e3, 3),
            "steps": steps,
            "steps_bs_gt1": multi,
            # String keys: the readback goes through JSON.
            "steps_by_bs": {str(bs): n for bs, n in sorted(t.steps_by_bs.items())},
        }

    # ---------------------------------------------------------------- admission

    def front_resumed(self, waiting_queue: IndexedReqList) -> None:
        """Move requests resumed after a retraction to the head of
        ``waiting_queue``, keeping the order within each group, so that
        ``allowance`` lets them in ahead of new arrivals."""
        if not any(req.retracted_stain for req in waiting_queue):
            return
        waiting_queue.reorder(
            [req for req in waiting_queue if req.retracted_stain]
            + [req for req in waiting_queue if not req.retracted_stain]
        )

    def allowance(
        self,
        *,
        waiting_queue: Sequence[Req],
        running_reqs: Sequence[Req],
        free_slots: int,
    ) -> int:
        """How many requests from the head of ``waiting_queue`` may join this
        iteration; ``free_slots`` is max_running_requests minus the running batch."""
        self._guarded = 0
        if self.k <= 0:
            # Turned off at runtime: the usual allowance.
            return free_slots
        now = self._clock()
        # Rebuilt each call so requests that left the queue unadmitted drop out.
        self._waiting_since = {
            req.rid: self._waiting_since.get(req.rid, now) for req in waiting_queue
        }
        num_running = sum(1 for req in running_reqs if not req.finished())
        under_cap = max(0, self.k - num_running)
        if len(waiting_queue) <= under_cap or free_slots <= under_cap:
            return free_slots

        check_guard = self._hold_ticks % self.guard_every == 0
        self._hold_ticks += 1
        extra = self._num_exempt_after(
            waiting_queue, start=under_cap, now=now, check_guard=check_guard
        )
        allowed = min(free_slots, under_cap + extra)
        if allowed < min(len(waiting_queue), free_slots):
            self._stats.held_iters += 1
            self._totals.held_iters += 1
        self._guarded = allowed - under_cap
        return allowed

    def _num_exempt_after(
        self,
        waiting_queue: Sequence[Req],
        *,
        start: int,
        now: float,
        check_guard: bool = True,
    ) -> int:
        """Leading requests from ``start`` that skip the cap: health checks,
        resumed requests, or requests past the max wait. Rank-uniform when a
        guard is set. Without ``check_guard`` (a held iteration between guard
        checks) the clock is not read and nothing is reduced: only health checks
        and resumed requests, the same on every rank, pass."""
        guard = check_guard and not math.isinf(self.max_wait_s)
        if guard:
            self._totals.guard_checks += 1
        extra = 0
        for req in itertools.islice(waiting_queue, start, None):
            if is_health_check_req(req) or req.retracted_stain:
                extra += 1
            elif guard and now - self._waiting_since[req.rid] >= self.max_wait_s:
                extra += 1
            else:
                break
        if self._sync_groups and guard:
            t0 = time.perf_counter()
            flag = torch.tensor([extra], dtype=torch.int32)
            for group in self._sync_groups:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
            extra = int(flag.item())
            dt = time.perf_counter() - t0
            self._stats.reductions += 1
            self._totals.reductions += 1
            self._totals.reduce_s += dt
            self._totals.reduce_s_max = max(self._totals.reduce_s_max, dt)
        return extra

    def on_admitted(self, admitted: Sequence[Req]) -> None:
        now = self._clock()
        guarded, self._guarded = self._guarded, 0
        totals = self._totals
        for req in admitted:
            since = self._waiting_since.pop(req.rid, None)
            self._stats.admitted += 1
            totals.admitted += 1
            if since is not None and now - since > _HELD_MIN_WAIT_S:
                wait = now - since
                self._stats.held_admitted += 1
                self._stats.waits_s.append(wait)
                totals.held_admitted += 1
                totals.wait_s_sum += wait
                totals.wait_s_max = max(totals.wait_s_max, wait)
        self._stats.guard_admitted += guarded
        totals.guard_admitted += guarded
        self._stats.maybe_log(
            now=now, k=self.k, max_wait_s=self.max_wait_s, emit=self._log_stats
        )


def maybe_create_decode_admit_cap(
    *,
    k: int,
    max_wait_ms: Optional[float],
    sync_groups: Sequence[Optional[dist.ProcessGroup]],
    log_stats: bool,
    guard_every: Optional[int] = None,
    force: bool = False,
) -> Optional[DecodeAdmitCap]:
    """The decode admission cap; None when it is off (``k`` is 0), unless
    ``force`` (a runtime switch builds a live object, which k = 0 keeps off).
    ``guard_every`` None reads SGLANG_DECODE_ADMIT_GUARD_EVERY (default 1)."""
    if k <= 0 and not force:
        return None
    if guard_every is None:
        from sglang.srt.environ import envs

        guard_every = envs.SGLANG_DECODE_ADMIT_GUARD_EVERY.get()
    max_wait_s = math.inf if max_wait_ms is None else max_wait_ms / 1000.0
    cap = DecodeAdmitCap(
        k=max(0, k),
        max_wait_s=max_wait_s,
        sync_groups=[
            group
            for group in sync_groups
            if group is not None and dist.get_world_size(group) > 1
        ],
        log_stats=log_stats,
        guard_every=guard_every,
    )
    logger.info(
        "PD decode admit cap on: k=%d, max wait %s ms, guard every %d held "
        "iterations, %d sync groups",
        cap.k,
        _format_ms(cap.max_wait_s),
        cap.guard_every,
        len(cap._sync_groups),
    )
    return cap
