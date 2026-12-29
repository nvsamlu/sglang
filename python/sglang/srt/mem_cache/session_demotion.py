"""Session-aware prefix-cache demotion (opt-in: SGLANG_SESSION_DEMOTE, default 0 = off).

An agentic client tags each request with its session (``session_id``) and, for a
subagent, the session that spawned it (``parent_session_id``); Dynamo forwards
both from the x-dynamo-session-id / x-dynamo-parent-session-id headers. Two
length-blind signals then mark cached prompt KV that its session will not read
again, so eviction takes it before recency-ordered (LRU) KV:

* SUPERSEDE (bit 1): a session's new prompt does not extend its previous prompt
  (compaction, a context edit, a rewind). The previous prompt's branch past the
  point where the two prompts diverge is demoted once the new prompt is inserted.
* CHILDREN (bit 2): a session sends a request while one of its child sessions has
  no request live on this server. A synchronous subagent has returned by the time
  its parent resumes, so the child's branch is demoted.

Demotion lowers ``node.priority``; under the priority strategy eviction orders by
(priority, recency), so demoted KV goes first, in recency order, and only when
space is needed. Nothing is dropped early. A later match or insert that walks a
demoted node raises its priority back (the insert walk takes the max), so a wrong
guess costs at most the eviction it allowed. A walk stops at the first node that
another branch shares, so prefixes other sessions use are never demoted.

The policy reads request metadata and prompt token ids only: never output length,
recorded traces or future requests. Demotion state lives on every rank of a tree
group and changes only on events every rank sees in the same order (arrival,
release after the final insert), so the ranks' trees stay identical.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)

SUPERSEDE = 1
CHILDREN = 2
ALL_BITS = SUPERSEDE | CHILDREN

# Below every request priority; the Python TreeCore's root sits at -sys.maxsize.
DEMOTED_PRIORITY = -(1 << 62)


class DemotableTreeCore(Protocol):
    def demote_branch(
        self, leaf_id: int, keep_id: Optional[int], priority: int
    ) -> tuple[int, int]:
        """Lower the priority of ``leaf_id`` and its ancestors, up to (excluding) an
        ancestor-or-self of ``keep_id`` or a node another branch shares; return
        (nodes, tokens) demoted."""


class SessionDemoter:
    """Per-tree session bookkeeping and the two demotion rules."""

    def __init__(
        self,
        tree_core: DemotableTreeCore,
        mask: int,
        *,
        max_sessions: int = 1 << 16,
        live_ttl_s: float = 900.0,
        log_interval_s: float = 60.0,
        clock=time.monotonic,
    ) -> None:
        if mask & ~ALL_BITS or mask <= 0:
            raise ValueError(f"SGLANG_SESSION_DEMOTE must be in 1..{ALL_BITS}, got {mask}")
        self.tree_core = tree_core
        # The startup mask bounds what a runtime toggle may enable.
        self.startup_mask = mask
        self.mask = mask
        self.max_sessions = max_sessions
        self.live_ttl_s = live_ttl_s
        self._clock = clock
        # Stats line (logging only): the owner sets log_stats on one rank of the
        # tree group; at most one line per log_interval_s, only when a counter or
        # the session count changed since the last line.
        self.log_stats = False
        self.log_interval_s = log_interval_s
        self._last_log_t = -float("inf")
        self._last_logged: Optional[tuple] = None
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Forget every session (the tree was flushed)."""
        # session -> the leaf its last finished insert ended on
        self.last_leaf: OrderedDict[str, int] = OrderedDict()
        # parent session -> its child sessions (insertion-ordered)
        self.children: OrderedDict[str, dict[str, None]] = OrderedDict()
        # session -> {rid: arrival time} of its requests live on this server
        self.live: dict[str, dict[str, float]] = {}
        # child sessions demoted since their last request
        self.demoted: set[str] = set()
        self.stats = {
            "supersede_marks": 0,
            "child_marks": 0,
            "nodes": 0,
            "tokens": 0,
        }

    def set_mask(self, mask: int) -> None:
        """Runtime A/B switch (set_internal_state session_demote): a subset of the
        startup mask; 0 keeps plain recency. Forgets session state and counters,
        so flush the cache with it."""
        if mask & ~self.startup_mask or mask < 0:
            raise ValueError(
                f"session_demote must be a subset of the startup mask "
                f"{self.startup_mask}, got {mask}"
            )
        self.mask = mask
        self.reset()

    def _touch(self, table: OrderedDict, key: str, value: Any) -> None:
        table[key] = value
        table.move_to_end(key)
        while len(table) > self.max_sessions:
            table.popitem(last=False)

    def _is_live(self, session: str, now: float) -> bool:
        rids = self.live.get(session)
        if not rids:
            return False
        # A release this tracker never saw (e.g. a request refused before it held
        # KV) must not pin a session as busy forever.
        stale = [rid for rid, t in rids.items() if now - t > self.live_ttl_s]
        for rid in stale:
            del rids[rid]
        if not rids:
            del self.live[session]
            return False
        return True

    def _maybe_log(self, now: float) -> None:
        if not self.log_stats or now - self._last_log_t < self.log_interval_s:
            return
        s = self.stats
        snap = (
            self.mask,
            s["supersede_marks"],
            s["child_marks"],
            s["nodes"],
            s["tokens"],
            len(self.last_leaf),
            len(self.children),
        )
        if snap == self._last_logged:
            return
        self._last_log_t = now
        self._last_logged = snap
        logger.info(
            f"Session demotion stats: supersede_marks={s['supersede_marks']} "
            f"child_marks={s['child_marks']} nodes={s['nodes']} tokens={s['tokens']} "
            f"mask={self.mask} sessions={len(self.last_leaf)} "
            f"parents={len(self.children)} live_sessions={len(self.live)}"
        )

    def _demote(self, leaf_id: int, keep_id: Optional[int]) -> int:
        nodes, tokens = self.tree_core.demote_branch(leaf_id, keep_id, DEMOTED_PRIORITY)
        self.stats["nodes"] += nodes
        self.stats["tokens"] += tokens
        return nodes

    # ------------------------------------------------------------------ events

    def on_arrival(self, req: Req) -> None:
        """A request entered this server's scheduler."""
        now = self._clock()
        self._maybe_log(now)
        session = getattr(req, "session_id", None)
        if not session:
            return
        self.live.setdefault(session, {})[req.rid] = now
        self.demoted.discard(session)
        parent = getattr(req, "parent_session_id", None)
        if parent and parent != session:
            kids = self.children.get(parent)
            if kids is None:
                kids = {}
            kids[session] = None
            self._touch(self.children, parent, kids)
        if not self.mask & CHILDREN:
            return
        kids = self.children.get(session)
        if not kids:
            return
        for child in list(kids):
            if child in self.demoted or self._is_live(child, now):
                continue
            leaf = self.last_leaf.get(child)
            if leaf is None:
                continue
            self.demoted.add(child)
            if self._demote(leaf, None):
                self.stats["child_marks"] += 1

    def on_release(self, req: Req, *, inserted: bool) -> None:
        """A request left this server; ``inserted``: its prompt went into the tree
        and ``req.last_node`` is the leaf that insert ended on."""
        self._maybe_log(self._clock())
        session = getattr(req, "session_id", None)
        if not session:
            return
        rids = self.live.get(session)
        if rids is not None:
            rids.pop(req.rid, None)
            if not rids:
                del self.live[session]
        leaf = getattr(req, "last_node", None)
        if not inserted or leaf is None:
            return
        prev = self.last_leaf.get(session)
        if self.mask & SUPERSEDE and prev is not None and prev != leaf:
            if self._demote(prev, leaf):
                self.stats["supersede_marks"] += 1
        self._touch(self.last_leaf, session, leaf)

    def summary(self) -> dict:
        return {
            "mask": self.mask,
            "startup_mask": self.startup_mask,
            **self.stats,
            "sessions": len(self.last_leaf),
            "parents": len(self.children),
            "live_sessions": len(self.live),
        }
