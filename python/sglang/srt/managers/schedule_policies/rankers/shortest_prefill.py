"""Shortest prefill first: the least uncached prefill work goes first."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    QueueMatch,
    prefill_work,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class ShortestPrefillFirstRanker(BaseRanker):
    ranks_by_prefill_work = True

    def __init__(
        self,
        tree_cache: BasePrefixCache,
        aging_factor: float,
        priority_sign: Optional[int] = None,
    ):
        self.tree_cache = tree_cache
        self.aging_factor = aging_factor
        self.priority_sign = priority_sign
        self._sort_calls = 0
        # The shortest request in the highest priority leads each shared prefix.
        self.match_plan = QueueMatch(leader_key=self._leader_key)

    def _priority_tier(self, r: Req) -> int:
        return r.priority * self.priority_sign if self.priority_sign is not None else 0

    def _leader_key(self, r: Req) -> tuple[int, float]:
        return self._priority_tier(r), prefill_work(self.tree_cache, r)

    def size_class(
        self, r: Req, work: int, processed_tokens: int, *, in_progress: bool = False
    ) -> int:
        """Small-first class (SGLANG_PREFILL_SMALL_FIRST_TOKENS; 0 for every request
        when off): 0 a large request past the starvation guard, 1 the small class
        (at most N uncached tokens), 2 other large requests. ``in_progress``: the
        resumed chunked request, which has started and is never guard-aged."""
        small = envs.SGLANG_PREFILL_SMALL_FIRST_TOKENS.get()
        if small <= 0:
            return 0
        if work <= small:
            return 1
        guard = envs.SGLANG_PREFILL_SMALL_FIRST_GUARD_TOKENS.get()
        if (
            not in_progress
            and guard > 0
            and processed_tokens - r.arrival_processed_tokens >= guard
        ):
            return 0
        return 2

    def prefill_rank(
        self, r: Req, work: int, processed_tokens: int, *, in_progress: bool = False
    ) -> tuple[int, int, float]:
        # Aging lowers the rank by the prefill work done while the request
        # waited, bounding its wait to about work / factor processed tokens.
        # Under small-first it orders requests within their size class only.
        waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
        return (
            self._priority_tier(r),
            self.size_class(r, work, processed_tokens, in_progress=in_progress),
            work - self.aging_factor * waited_tokens,
        )

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        def key(r: Req):
            tier, size_class, rank = self.prefill_rank(
                r, prefill_work(self.tree_cache, r), processed_tokens
            )
            return (
                tier,
                r.rid in temporary_deprioritized,
                size_class,
                rank,
                r.time_stats.wait_queue_entry_time,
            )

        waiting_queue.sort(key=key)
        self._sort_calls += 1
        if waiting_queue and self._sort_calls % 128 == 1:
            logger.info(
                "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d",
                len(waiting_queue),
                prefill_work(self.tree_cache, waiting_queue[0]),
            )
