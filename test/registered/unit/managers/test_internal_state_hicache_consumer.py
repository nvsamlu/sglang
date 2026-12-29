import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Counter:
    def __init__(self, consumer_index):
        self.consumer_index = consumer_index
        self.calls = []

    def set_consumer(self, index):
        self.calls.append(index)
        self.consumer_index = index


class TestInternalStateHiCacheConsumer(CustomTestCase):
    def tearDown(self):
        rc.reset_context()

    def _controller(self, worker):
        rc.reset_context()
        rc.publish(
            ServerArgs(model_path="dummy", pp_max_micro_batch_size=36),
            role="test",
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_running_requests = 36
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.running_batch = SimpleNamespace(batch_is_full=False)
        if worker is not None:
            scheduler.tp_worker = worker
        return SchedulerInternalStateController(scheduler, record_step_time=False)

    def test_update_clears_a_stale_load_consumer(self):
        # A recapture after a load-back must not wait on the last batch's
        # load events (cudaErrorStreamCaptureIsolation).
        counter = _Counter(consumer_index=2)
        controller = self._controller(
            SimpleNamespace(hicache_layer_transfer_counter=counter)
        )
        out = controller.set_internal_state(
            SetInternalStateReq(server_args={"pp_max_micro_batch_size": 36})
        )
        self.assertTrue(out.updated)
        self.assertEqual(counter.consumer_index, -1)

    def test_rejected_update_leaves_the_consumer(self):
        counter = _Counter(consumer_index=1)
        controller = self._controller(
            SimpleNamespace(hicache_layer_transfer_counter=counter)
        )
        out = controller.set_internal_state(
            SetInternalStateReq(server_args={"no_such_key": 1})
        )
        self.assertFalse(out.updated)
        self.assertEqual(counter.calls, [])

    def test_no_hicache_and_no_worker(self):
        for worker in (None, SimpleNamespace(hicache_layer_transfer_counter=None)):
            controller = self._controller(worker)
            out = controller.set_internal_state(
                SetInternalStateReq(server_args={"pp_max_micro_batch_size": 36})
            )
            self.assertTrue(out.updated)


if __name__ == "__main__":
    unittest.main()
