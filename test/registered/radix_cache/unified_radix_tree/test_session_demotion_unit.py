"""CPU unit test of session demotion (SGLANG_SESSION_DEMOTE), torch-free.

Loads mem_cache/session_demotion.py by path and the Python TreeCore's real
``demote_branch`` (lifted from unified_tree_core.py with ast) onto a toy radix
tree, then drives the demoter with the events the scheduler sends (arrival,
release after the final insert).

Usage:
    python3 test_session_demotion_unit.py
"""

import ast
import importlib.util
import itertools
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


def _load_demotion():
    spec = importlib.util.spec_from_file_location(
        "session_demotion_under_test", SRT / "mem_cache" / "session_demotion.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_demote_branch():
    src = (SRT / "mem_cache" / "unified_cache" / "unified_tree_core.py").read_text()
    for cls in ast.parse(src).body:
        if isinstance(cls, ast.ClassDef) and cls.name == "UnifiedTreeCore":
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "demote_branch":
                    mod = ast.Module(body=[fn], type_ignores=[])
                    ns = {"Optional": Optional, "NodeId": int}
                    exec(compile(mod, "unified_tree_core.py", "exec"), ns)
                    return ns["demote_branch"]
    raise AssertionError("UnifiedTreeCore.demote_branch not found")


sd = _load_demotion()
DEMOTE_BRANCH = _load_demote_branch()
_ids = itertools.count(1)


class Node:
    def __init__(self, parent, ntok, priority=0):
        self.id = next(_ids)
        self.parent = parent
        self.children = {}
        self.key = list(range(ntok)) if ntok else None
        self.priority = priority
        if parent is not None:
            parent.children[self.id] = self


class ToyCore:
    """Node arena + root, the parts demote_branch reads."""

    demote_branch = DEMOTE_BRANCH

    def __init__(self):
        self.root_node = Node(None, 0, priority=-sys.maxsize)
        self._node_arena = {self.root_node.id: self.root_node}

    def add(self, parent, ntok):
        n = Node(parent, ntok)
        self._node_arena[n.id] = n
        return n

    def split(self, node, ntok_prefix):
        """Radix split as the Python core does it: a new prefix node takes the
        child's priority; the original id keeps the suffix."""
        parent = node.parent
        del parent.children[node.id]
        prefix = Node(parent, ntok_prefix, priority=node.priority)
        self._node_arena[prefix.id] = prefix
        node.parent = prefix
        prefix.children[node.id] = node
        node.key = node.key[ntok_prefix:]
        return prefix

    def remove(self, node):
        del node.parent.children[node.id]
        self._node_arena.pop(node.id)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def req(rid, session, leaf=None, parent=None):
    return SimpleNamespace(
        rid=rid,
        session_id=session,
        parent_session_id=parent,
        last_node=leaf.id if leaf is not None else None,
    )


D = sd.DEMOTED_PRIORITY


class TestDemoteBranch(unittest.TestCase):
    def setUp(self):
        self.core = ToyCore()
        r = self.core.root_node
        self.sys = self.core.add(r, 640)  # shared prefix, two sessions below
        self.a1 = self.core.add(self.sys, 128)
        self.a2 = self.core.add(self.a1, 64)
        self.b1 = self.core.add(self.sys, 256)

    def test_walk_stops_at_shared_node(self):
        n, t = self.core.demote_branch(self.a2.id, None, D)
        self.assertEqual((n, t), (2, 192))
        self.assertEqual((self.a2.priority, self.a1.priority), (D, D))
        self.assertEqual(self.sys.priority, 0)
        self.assertEqual(self.b1.priority, 0)

    def test_keep_path_is_untouched(self):
        n, _ = self.core.demote_branch(self.a2.id, self.a2.id, D)
        self.assertEqual(n, 0)
        c = self.core.add(self.a1, 64)  # a2's sibling: the new prompt
        n, t = self.core.demote_branch(self.a2.id, c.id, D)
        self.assertEqual((n, t), (1, 64))
        self.assertEqual(self.a1.priority, 0)

    def test_start_node_with_children_is_left(self):
        self.core.add(self.a2, 64)  # another request extended a2
        self.assertEqual(self.core.demote_branch(self.a2.id, None, D), (0, 0))

    def test_gone_and_root_ids(self):
        gone = self.a2.id
        self.core.remove(self.a2)
        self.assertEqual(self.core.demote_branch(gone, None, D), (0, 0))
        root = self.core.root_node.id
        self.assertEqual(self.core.demote_branch(root, None, D), (0, 0))

    def test_idempotent(self):
        self.core.demote_branch(self.a2.id, None, D)
        self.assertEqual(self.core.demote_branch(self.a2.id, None, D), (0, 0))


class TestSessionDemoter(unittest.TestCase):
    def setUp(self):
        self.core = ToyCore()
        self.clock = Clock()
        self.sys = self.core.add(self.core.root_node, 640)

    def demoter(self, mask=sd.ALL_BITS, **kw):
        return sd.SessionDemoter(self.core, mask, clock=self.clock, **kw)

    def test_supersede_demotes_divergent_suffix(self):
        d = self.demoter()
        p1 = self.core.add(self.sys, 1024)
        d.on_arrival(req("r1", "s"))
        d.on_release(req("r1", "s", p1), inserted=True)
        # Compaction: the next prompt shares 256 tokens of p1, then diverges.
        d.on_arrival(req("r2", "s"))
        stem = self.core.split(p1, 256)
        p2 = self.core.add(stem, 512)
        d.on_release(req("r2", "s", p2), inserted=True)
        self.assertEqual(p1.priority, D)  # the 768-token suffix
        self.assertEqual((stem.priority, p2.priority, self.sys.priority), (0, 0, 0))
        self.assertEqual(d.stats["supersede_marks"], 1)
        self.assertEqual(d.stats["tokens"], 768)

    def test_extension_demotes_nothing(self):
        d = self.demoter()
        p1 = self.core.add(self.sys, 1024)
        d.on_release(req("r1", "s", p1), inserted=True)
        p2 = self.core.add(p1, 512)
        d.on_release(req("r2", "s", p2), inserted=True)
        self.assertEqual(p1.priority, 0)
        self.assertEqual(d.stats["supersede_marks"], 0)

    def test_abort_or_no_insert_keeps_state(self):
        d = self.demoter()
        p1 = self.core.add(self.sys, 1024)
        d.on_release(req("r1", "s", p1), inserted=True)
        other = self.core.add(self.sys, 64)
        d.on_release(req("r2", "s", other), inserted=False)
        self.assertEqual(p1.priority, 0)
        self.assertEqual(d.last_leaf["s"], p1.id)

    def test_children_demoted_when_parent_resumes(self):
        d = self.demoter()
        parent_leaf = self.core.add(self.sys, 2048)
        d.on_arrival(req("p1", "P"))
        d.on_release(req("p1", "P", parent_leaf), inserted=True)
        kid = self.core.add(self.sys, 4096)
        d.on_arrival(req("c1", "C", parent="P"))
        # Parent request while the child is live: the child is kept.
        d.on_arrival(req("p2", "P"))
        self.assertEqual(kid.priority, 0)
        d.on_release(req("c1", "C", kid), inserted=True)
        d.on_release(req("p2", "P", parent_leaf), inserted=True)
        # Child done; the parent resumes.
        d.on_arrival(req("p3", "P"))
        self.assertEqual(kid.priority, D)
        self.assertEqual(parent_leaf.priority, 0)
        self.assertEqual(d.stats["child_marks"], 1)
        # Marked once until the child sends again.
        d.on_arrival(req("p4", "P"))
        self.assertEqual(d.stats["child_marks"], 1)
        d.on_arrival(req("c2", "C", parent="P"))
        self.assertNotIn("C", d.demoted)

    def test_stale_live_entry_expires(self):
        d = self.demoter(live_ttl_s=900.0)
        kid = self.core.add(self.sys, 4096)
        d.on_arrival(req("c1", "C", parent="P"))
        d.on_release(req("c1", "C", kid), inserted=True)
        d.on_arrival(req("c2", "C", parent="P"))  # never released
        self.clock.t = 100.0
        d.on_arrival(req("p1", "P"))
        self.assertEqual(kid.priority, 0)
        self.clock.t = 1001.0
        d.on_arrival(req("p2", "P"))
        self.assertEqual(kid.priority, D)

    def test_mask_gates_each_rule(self):
        d = self.demoter(mask=sd.SUPERSEDE)
        kid = self.core.add(self.sys, 4096)
        d.on_arrival(req("c1", "C", parent="P"))
        d.on_release(req("c1", "C", kid), inserted=True)
        d.on_arrival(req("p1", "P"))
        self.assertEqual(kid.priority, 0)
        with self.assertRaises(ValueError):
            d.set_mask(sd.CHILDREN)
        d.set_mask(0)
        p1 = self.core.add(self.sys, 64)
        p2 = self.core.add(self.sys, 64)
        d.on_release(req("r1", "s", p1), inserted=True)
        d.on_release(req("r2", "s", p2), inserted=True)
        self.assertEqual(p1.priority, 0)

    def test_set_mask_resets_state(self):
        d = self.demoter()
        p1 = self.core.add(self.sys, 64)
        d.on_release(req("r1", "s", p1), inserted=True)
        d.set_mask(sd.ALL_BITS)
        self.assertEqual(len(d.last_leaf), 0)
        self.assertEqual(d.summary()["sessions"], 0)

    def test_sessionless_requests_are_ignored(self):
        d = self.demoter()
        p1 = self.core.add(self.sys, 64)
        d.on_arrival(req("r1", None))
        d.on_release(req("r1", None, p1), inserted=True)
        self.assertEqual(d.summary()["sessions"], 0)

    def test_session_table_is_capped(self):
        d = self.demoter(max_sessions=4)
        for i in range(10):
            leaf = self.core.add(self.sys, 64)
            d.on_release(req(f"r{i}", f"s{i}", leaf), inserted=True)
        self.assertEqual(list(d.last_leaf), ["s6", "s7", "s8", "s9"])

    def test_bad_startup_mask(self):
        for mask in (0, 4, -1):
            with self.assertRaises(ValueError):
                self.demoter(mask=mask)


class TestStatsLogLine(unittest.TestCase):
    """The rate-limited stats line: on the logging rank, nonzero mask only."""

    def setUp(self):
        self.core = ToyCore()
        self.clock = Clock()
        self.sys = self.core.add(self.core.root_node, 640)

    def supersede(self, d, i):
        p1 = self.core.add(self.sys, 64)
        p2 = self.core.add(self.sys, 64)
        d.on_release(req(f"a{i}", f"s{i}", p1), inserted=True)
        d.on_release(req(f"b{i}", f"s{i}", p2), inserted=True)

    def lines(self, cm):
        return [r.getMessage() for r in cm.records if "Session demotion stats" in r.getMessage()]

    def test_fires_on_logging_rank_and_is_rate_limited(self):
        d = sd.SessionDemoter(self.core, sd.ALL_BITS, clock=self.clock)
        d.log_stats = True
        with self.assertLogs(sd.logger, "INFO") as cm:
            self.supersede(d, 0)  # first event logs the starting state (liveness)
            d.on_arrival(req("x", "s0"))
            self.clock.t = 30.0
            self.supersede(d, 1)  # within 60 s: silent
            d.on_arrival(req("y", "s1"))
            self.clock.t = 61.0
            d.on_arrival(req("z", "s1"))  # counters changed, 60 s on: logs
            self.clock.t = 200.0
            d.on_arrival(req("w", "s1"))  # nothing changed: silent
        got = self.lines(cm)
        self.assertEqual(len(got), 2, got)
        self.assertTrue(
            got[0].startswith(
                "Session demotion stats: supersede_marks=0 child_marks=0 nodes=0 tokens=0"
            ),
            got[0],
        )
        self.assertTrue(
            got[1].startswith(
                "Session demotion stats: supersede_marks=2 child_marks=0 nodes=2 tokens=128"
            ),
            got[1],
        )

    def test_silent_off_the_logging_rank(self):
        d = sd.SessionDemoter(self.core, sd.ALL_BITS, clock=self.clock)
        self.assertFalse(d.log_stats)  # the owner opts one rank in
        with self.assertNoLogs(sd.logger, "INFO"):
            for i in range(3):
                self.clock.t += 100.0
                self.supersede(d, i)
                d.on_arrival(req(f"x{i}", f"s{i}"))

    def test_silent_at_zero(self):
        # SGLANG_SESSION_DEMOTE=0: no demoter is built (mask 0 is refused), and the
        # cache only builds one, and opts a rank into the line, when it is nonzero.
        with self.assertRaises(ValueError):
            sd.SessionDemoter(self.core, 0)
        src = (SRT / "mem_cache" / "unified_radix_cache.py").read_text()
        build = src.index("SessionDemoter(self.tree_core, demote_mask)")
        guard = src.rindex("if demote_mask and not self.disable:", 0, build)
        self.assertLess(build - guard, 1200)
        opt_in = src.index("self.session_demoter.log_stats = (")
        self.assertIn(
            "if self.session_demoter is not None:", src[opt_in - 120 : opt_in]
        )


if __name__ == "__main__":
    unittest.main()
