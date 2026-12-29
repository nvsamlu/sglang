"""SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES: a queued request whose device +
host prefix shrank before admission may still look the lost span up in L3 after
its paced miss polls spent the re-issue cap, up to its own budget. Unset, past
the cap the shorter match is admitted as is (unchanged behaviour)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MAX_ATTEMPTS = 8


def _sched():
    sched = SimpleNamespace(
        tree_cache=SimpleNamespace(buffer_pipeline=None),
        _prefetch_kvcache=Mock(),
        _retry_storage_prefetch=Mock(),
    )
    return sched


def _req(*, attempts, last_match, prefix, host, requeries=0):
    return SimpleNamespace(
        rid="r",
        storage_prefetch_retry_attempts=attempts,
        storage_prefetch_last_match_len=last_match,
        prefix_len=prefix,
        host_hit_length=host,
        storage_hit_loss_requeries=requeries,
    )


class TestStorageHitLossRequery(CustomTestCase):
    def setUp(self):
        memory = SimpleNamespace(
            hicache_storage_prefetch_retry_max_attempts=_MAX_ATTEMPTS
        )
        patcher = patch(
            "sglang.srt.managers.scheduler.get_memory", return_value=memory
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _call(self, sched, req):
        return Scheduler._prefetch_after_device_hit_loss(sched, req)

    def test_unset_admits_the_shorter_match_past_the_cap(self):
        sched = _sched()
        req = _req(attempts=_MAX_ATTEMPTS, last_match=4096, prefix=1024, host=1024)
        self.assertFalse(self._call(sched, req))
        self.assertEqual(req.storage_prefetch_last_match_len, 2048)
        sched._prefetch_kvcache.assert_not_called()
        sched._retry_storage_prefetch.assert_not_called()

    def test_unset_never_reads_the_requery_count(self):
        sched = _sched()
        req = _req(attempts=_MAX_ATTEMPTS, last_match=4096, prefix=0, host=0)
        del req.storage_hit_loss_requeries
        self.assertFalse(self._call(sched, req))

    def test_budget_requeries_past_the_cap_then_admits(self):
        sched = _sched()
        req = _req(attempts=_MAX_ATTEMPTS, last_match=4096, prefix=1024, host=1024)
        with envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.override(1):
            self.assertTrue(self._call(sched, req))
            self.assertEqual(req.storage_hit_loss_requeries, 1)
            sched._prefetch_kvcache.assert_called_once_with(req)
            sched._retry_storage_prefetch.assert_not_called()
            # The lookup re-plans from the current match; another shrink past
            # the spent budget admits as before.
            req.storage_prefetch_last_match_len = 2048
            req.prefix_len, req.host_hit_length = 512, 512
            self.assertFalse(self._call(sched, req))
            self.assertEqual(req.storage_prefetch_last_match_len, 1024)
            self.assertEqual(sched._prefetch_kvcache.call_count, 1)

    def test_no_shrink_issues_nothing(self):
        sched = _sched()
        req = _req(attempts=_MAX_ATTEMPTS, last_match=2048, prefix=1024, host=1024)
        with envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.override(2):
            self.assertFalse(self._call(sched, req))
        sched._prefetch_kvcache.assert_not_called()

    def test_under_the_cap_the_shared_reissue_runs_and_the_budget_is_kept(self):
        sched = _sched()
        req = _req(attempts=3, last_match=4096, prefix=1024, host=1024)
        with envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.override(2):
            self.assertTrue(self._call(sched, req))
        sched._retry_storage_prefetch.assert_called_once_with(req)
        sched._prefetch_kvcache.assert_not_called()
        self.assertEqual(req.storage_hit_loss_requeries, 0)


if __name__ == "__main__":
    unittest.main()
