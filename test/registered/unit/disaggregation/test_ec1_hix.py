"""engine-c1 'hix' (SGLANG_EC1_CP_HOST_INDICES): CPU tests.

1. Decision table of _send_takes_host_indices: with hix off it equals stock's expression on every
   combination; with hix on only the all-CP-ranks / kv shard 1 / no layer split case changes, and
   not under staging.
2. The CP filter is positional: sends built on a host tensor whose values land AFTER the filter
   (an async copy still in flight) give the same pages and index slices as stock's completed copy.
3. CommonKVSender._prepare_send_indices on such a tensor: same chunks, slices and last-chunk flags
   as on a completed numpy copy, over whole multi-chunk sends on every CP rank.
4. Engage line once, decline line once per reason, stats counters, runtime switch.
"""

import logging
import types
import unittest
from unittest import mock

import numpy as np
import torch

from sglang.srt.disaggregation import prefill as P
from sglang.srt.disaggregation.common import conn as C
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.utils import filter_kv_indices_for_cp_rank


def _stock(sender, layer_split):
    """Stock 8839824a7f _send_takes_host_indices, verbatim logic."""
    return getattr(sender, "supports_host_tensor_indices", False) and (
        getattr(sender, "filters_shard_indices_after_copy", False)
        if sender.kv_mgr.kv_shard_size > 1
        else not (sender.kv_mgr.enable_all_cp_ranks_for_transfer and not layer_split)
    )


def _sender(supports, shard, all_cp, filters_after=None, cp_rank=0, cp_size=4):
    kv_mgr = types.SimpleNamespace(
        kv_shard_size=shard,
        enable_all_cp_ranks_for_transfer=all_cp,
        attn_cp_rank=cp_rank,
        attn_cp_size=cp_size,
        attn_tp_rank=0,
    )
    s = types.SimpleNamespace(kv_mgr=kv_mgr)
    if supports is not None:
        s.supports_host_tensor_indices = supports
    if filters_after is not None:
        s.filters_shard_indices_after_copy = filters_after
    return s


def _reset(runtime):
    P._EC1_HIX.update(
        runtime=runtime,
        engaged_logged=False,
        declined=set(),
        last_stats_t=0.0,
        rank="",
    )
    for k in P._EC1_HIX["stats"]:
        P._EC1_HIX["stats"][k] = 0


class TestDecision(unittest.TestCase):
    def _grid(self):
        for supports in (None, False, True):
            for shard in (1, 2):
                for all_cp in (False, True):
                    for filters_after in (None, False, True):
                        for layer_split in (False, True):
                            for staging in (False, True):
                                yield supports, shard, all_cp, filters_after, layer_split, staging

    def test_off_equals_stock(self):
        n = 0
        for supports, shard, all_cp, fa, split, staging in self._grid():
            _reset(0)
            s = _sender(supports, shard, all_cp, fa)
            par = types.SimpleNamespace(enable_dsa_cache_layer_split=split)
            with mock.patch.object(P, "get_parallel", return_value=par):
                got = P._send_takes_host_indices(s, staging)
            self.assertEqual(bool(got), bool(_stock(s, split)), (supports, shard, all_cp, fa, split, staging))
            n += 1
        self.assertEqual(n, 144)

    def test_on_changes_only_all_cp_shard1(self):
        changed = []
        for supports, shard, all_cp, fa, split, staging in self._grid():
            _reset(1)
            s = _sender(supports, shard, all_cp, fa)
            par = types.SimpleNamespace(enable_dsa_cache_layer_split=split)
            with mock.patch.object(P, "get_parallel", return_value=par):
                got = bool(P._send_takes_host_indices(s, staging))
            want = bool(_stock(s, split))
            if got != want:
                changed.append((supports, shard, all_cp, fa, split, staging))
                self.assertTrue(got)
        # Exactly: supports, shard 1, all-CP, no layer split, no staging (any filters_after attr).
        self.assertEqual(len(changed), 3)
        for supports, shard, all_cp, fa, split, staging in changed:
            self.assertEqual((supports, shard, all_cp, split, staging), (True, 1, True, False, False))


class TestCpFilterPositional(unittest.TestCase):
    def test_late_values(self):
        rng = np.random.default_rng(7)
        cases = 0
        for total in (1, 2, 3, 5, 17, 64, 257, 1000):
            final = rng.integers(0, 1 << 20, size=total).astype(np.int64)
            for cp_size in (1, 2, 4, 8):
                for rank in range(cp_size):
                    # split the send into chunks like a chunked prefill does
                    cuts = sorted(set([0, total] + list(rng.integers(0, total + 1, size=3))))
                    for a, b in zip(cuts[:-1], cuts[1:]):
                        kv_mgr = types.SimpleNamespace(attn_cp_rank=rank, attn_cp_size=cp_size)
                        ref_idx, ref_sl = filter_kv_indices_for_cp_rank(
                            kv_mgr, final[a:b], slice(a, b), total_pages=total
                        )
                        host = torch.full((b - a,), -1, dtype=torch.int64)  # copy not landed yet
                        got_idx, got_sl = filter_kv_indices_for_cp_rank(
                            kv_mgr, host, slice(a, b), total_pages=total
                        )
                        host.copy_(torch.from_numpy(final[a:b]))  # the copy lands
                        self.assertEqual(got_sl, ref_sl)
                        np.testing.assert_array_equal(got_idx.numpy(), ref_idx)
                        cases += 1
        self.assertGreater(cases, 300)


class TestPrepareSendIndices(unittest.TestCase):
    def _mk(self, total, rank, cp_size):
        s = C.CommonKVSender.__new__(C.CommonKVSender)
        s.curr_idx = 0
        s.num_kv_indices = total
        s.kv_mgr = types.SimpleNamespace(
            kv_shard_size=1,
            enable_all_cp_ranks_for_transfer=True,
            attn_cp_rank=rank,
            attn_cp_size=cp_size,
            is_dummy_cp_rank=False,
        )
        return s

    def test_chunks_match(self):
        rng = np.random.default_rng(11)
        par = types.SimpleNamespace(enable_dsa_cache_layer_split=False)
        n = 0
        with mock.patch.object(C, "get_parallel", return_value=par):
            for total in (3, 40, 129, 700):
                final = rng.integers(0, 1 << 20, size=total).astype(np.int64)
                cuts = sorted(set([0, total] + list(rng.integers(1, total, size=4))))
                for cp_size in (2, 4):
                    for rank in range(cp_size):
                        ref, got = self._mk(total, rank, cp_size), self._mk(total, rank, cp_size)
                        for a, b in zip(cuts[:-1], cuts[1:]):
                            r = ref._prepare_send_indices(final[a:b].copy())
                            host = torch.zeros(b - a, dtype=torch.int64)
                            g = got._prepare_send_indices(host)
                            host.copy_(torch.from_numpy(final[a:b]))
                            self.assertEqual(r[1:], g[1:])
                            np.testing.assert_array_equal(np.asarray(g[0]), r[0])
                            n += 1
        self.assertGreater(n, 30)


class TestLines(unittest.TestCase):
    def test_engage_decline_stats(self):
        _reset(1)
        par = types.SimpleNamespace(enable_dsa_cache_layer_split=False)
        with mock.patch.object(P, "get_parallel", return_value=par):
            with self.assertLogs(P.logger, level=logging.INFO) as cm:
                for _ in range(3):
                    self.assertTrue(P._send_takes_host_indices(_sender(True, 1, True, cp_rank=2)))
                self.assertFalse(P._send_takes_host_indices(_sender(True, 1, True), True))
                self.assertFalse(P._send_takes_host_indices(_sender(True, 1, True), True))
                # warmup / health-check requests: FakeKVSender, never a decline line
                fake = FakeKVSender.__new__(FakeKVSender)
                fake.kv_mgr = _sender(True, 1, True).kv_mgr
                self.assertFalse(P._send_takes_host_indices(fake))
                self.assertNotIn("sender takes no host-tensor indices", P._EC1_HIX["declined"])
                self.assertFalse(P._send_takes_host_indices(_sender(False, 1, True)))
                P._ec1_hix_count("host_sends")
                P._ec1_hix_count("prefetch_used")
        out = "\n".join(cm.output)
        self.assertEqual(out.count("CP host-index sends engaged"), 1)
        self.assertIn("attn_cp_rank 2/4", out)
        self.assertEqual(out.count("declined (staging buffer on)"), 1)
        self.assertEqual(out.count("declined (sender takes no host-tensor indices)"), 1)
        self.assertEqual(out.count("engine-c1 hix stats:"), 1)
        summ = P.ec1_hix_summary()
        self.assertEqual(summ["host_sends"], 1)
        self.assertEqual(summ["prefetch_used"], 1)
        self.assertEqual(summ["runtime"], 1)

    def test_runtime_switch_and_env_default(self):
        _reset(None)
        with mock.patch.object(P.envs.SGLANG_EC1_CP_HOST_INDICES, "get", return_value=False):
            self.assertFalse(P._ec1_hix_enabled())
        self.assertEqual(P.ec1_hix_set_runtime(1), 0)
        self.assertTrue(P._ec1_hix_enabled())
        self.assertEqual(P.ec1_hix_set_runtime(0), 1)
        self.assertFalse(P._ec1_hix_enabled())
        _reset(None)
        with mock.patch.object(P.envs.SGLANG_EC1_CP_HOST_INDICES, "get", return_value=True):
            self.assertTrue(P._ec1_hix_enabled())

    def test_counts_inert_when_not_engaged(self):
        _reset(0)
        P._ec1_hix_count("host_sends")
        self.assertEqual(P._EC1_HIX["stats"]["host_sends"], 0)


class TestLoopEntry(unittest.TestCase):
    """Log-only at-ready line: the static half of the send decision for the real sender class."""

    class _Mooncake:
        supports_host_tensor_indices = True

    class _NoHost:
        pass

    class _Nixl:
        @property
        def supports_host_tensor_indices(self):
            return True

    def _run(self, sender_cls, shard=1, all_cp=True, staging=False, layer_split=False, runtime=1):
        _reset(runtime)
        kv_mgr = _sender(True, shard, all_cp, cp_rank=1).kv_mgr
        sched = types.SimpleNamespace(
            disagg_prefill_bootstrap_queue=types.SimpleNamespace(kv_manager=kv_mgr, transfer_backend="mooncake"),
            enable_staging=staging,
        )
        par = types.SimpleNamespace(enable_dsa_cache_layer_split=layer_split)
        with mock.patch.object(P, "get_parallel", return_value=par), mock.patch.object(
            P, "get_kv_class", return_value=sender_cls
        ):
            with self.assertLogs(P.logger, level=logging.INFO) as cm:
                P.logger.info("marker")
                P._ec1_hix_loop_entry(sched)
        return "\n".join(cm.output)

    def test_ready_line(self):
        out = self._run(self._Mooncake)
        self.assertEqual(out.count("engine-c1 hix: loop entry: host-index sends ready"), 1)
        self.assertIn("sender _Mooncake) attn_cp_rank 1/4", out)
        self.assertNotIn("declined", out)
        # the first-send engaged line still prints once, at the first real send
        self.assertFalse(P._EC1_HIX["engaged_logged"])

    def test_declines_and_silence(self):
        self.assertIn("declined (sender takes no host-tensor indices)", self._run(self._NoHost))
        self.assertIn("declined (KV shard group > 1", self._run(self._Mooncake, shard=2))
        self.assertIn("declined (staging buffer on)", self._run(self._Mooncake, staging=True))
        for kw in ({"all_cp": False}, {"layer_split": True}, {"runtime": 0}):
            out = self._run(self._Mooncake, **kw)
            self.assertNotIn("engine-c1 hix", out, kw)
        out = self._run(self._Nixl)  # instance-dependent property: left to the first send
        self.assertNotIn("engine-c1 hix", out)


if __name__ == "__main__":
    unittest.main()
