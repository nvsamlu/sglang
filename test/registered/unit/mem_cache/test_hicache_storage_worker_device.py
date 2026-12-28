"""HiCache storage workers bind the rank's CUDA device before they run.

New threads start on CUDA device 0; a storage backend that issues device work
from its caller's thread (Mooncake's NVLink transport) would otherwise open a
context, streams and events on device 0 from every non-zero rank."""

import threading
import unittest
from unittest.mock import patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import (
    HiCacheController,
    storage_worker_device_index,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStorageWorkerDeviceIndex(CustomTestCase):
    def test_no_cuda_or_non_cuda_device(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertIsNone(storage_worker_device_index("cuda:1"))
        with patch.object(torch.cuda, "is_available", return_value=True):
            self.assertIsNone(storage_worker_device_index("cpu"))
            self.assertIsNone(storage_worker_device_index(object()))

    def test_explicit_index_wins(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "current_device", return_value=0
        ):
            self.assertEqual(storage_worker_device_index("cuda:3"), 3)
            self.assertEqual(storage_worker_device_index(torch.device("cuda", 2)), 2)

    def test_bare_cuda_takes_the_constructing_thread_device(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "current_device", return_value=1
        ):
            self.assertEqual(storage_worker_device_index("cuda"), 1)


class TestStorageWorkerBinds(CustomTestCase):
    def _run(self, cls, device_index):
        cc = cls.__new__(cls)
        cc._storage_worker_failures = {}
        if device_index is not None:
            cc._storage_worker_device = device_index
        calls = []
        bound_in = []

        def target():
            calls.append(("target", threading.get_ident()))

        def set_device(index):
            calls.append(("set_device", index))
            bound_in.append(threading.get_ident())

        with patch.object(cache_controller.torch.cuda, "set_device", side_effect=set_device):
            worker = cc._start_storage_worker("hicache-prefetch-io", target)
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        return calls, bound_in, worker

    def test_worker_binds_before_its_loop(self):
        for cls in (HiCacheController, HybridCacheController):
            with self.subTest(controller=cls.__name__):
                calls, bound_in, worker = self._run(cls, 2)
                self.assertEqual([c[0] for c in calls], ["set_device", "target"])
                self.assertEqual(calls[0][1], 2)
                # bound in the worker thread itself, not the starter
                self.assertEqual(bound_in, [calls[1][1]])
                self.assertNotEqual(bound_in[0], threading.get_ident())

    def test_unknown_device_leaves_thread_alone(self):
        calls, _, _ = self._run(HiCacheController, None)
        self.assertEqual([c[0] for c in calls], ["target"])


if __name__ == "__main__":
    unittest.main()
