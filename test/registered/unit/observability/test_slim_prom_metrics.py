"""Campaign slim server metrics: by default the scheduler collector does not register the heavy Prometheus
families (they made ~60 % of aiperf's server_metrics_export.json); SGLANG_FULL_PROM_METRICS=1 registers them all.
Every update path on a slimmed family stays callable, and the families the benchmark reads stay registered."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import prometheus_client

from sglang.srt.environ import envs
from sglang.srt.observability.metrics_collector import (
    DPBalanceStats,
    SchedulerMetricsCollector,
    SchedulerStats,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_HEAVY = (
    "sglang:per_stage_req_latency_seconds",
    "sglang:scheduler_stage_seconds",
    "sglang:queue_time_seconds",
    "sglang:kv_transfer_bootstrap_ms",
    "sglang:kv_transfer_alloc_ms",
    "sglang:dp_attention_tokens",
    "sglang:dp_attention_steps",
    "sglang:dp_attention_pairs",
    "sglang:dp_attention_token_imbalance_ratio",
    "sglang:dp_attention_sync_wait_seconds",
)
_KEPT = (
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:realtime_spec_verify_calls",
    "sglang:prefill_effective_tokens",
    "sglang:kv_transfer_latency_ms",
)


def _collector(registry):
    with (
        mock.patch("sglang.srt.observability.metrics_collector.GaugeHistogram"),
        mock.patch(
            "sglang.srt.observability.metrics_collector.get_schedule",
            return_value=SimpleNamespace(
                prefill_delayer_max_delay_passes=10,
                prefill_delayer_forward_passes_buckets=None,
                prefill_delayer_wait_seconds_buckets=None,
            ),
        ),
        mock.patch("prometheus_client.Gauge", partial(prometheus_client.Gauge, registry=registry)),
        mock.patch("prometheus_client.Counter", partial(prometheus_client.Counter, registry=registry)),
        mock.patch("prometheus_client.Histogram", partial(prometheus_client.Histogram, registry=registry)),
    ):
        return SchedulerMetricsCollector(labels={"model_name": "test", "moe_ep_rank": 1}, server_args=None)


def _exercise(c):
    # every update path of a slimmed family, plus a stats pass
    c.observe_per_stage_req_latency("prefill_forward", 0.01)
    c.observe_queue_time(0.02)
    c.observe_kv_transfer_bootstrap(1.0, 2.0)
    c.increment_scheduler_stage_seconds("recv_requests", 0.001)
    stats = DPBalanceStats.create(
        local_tokens=4,
        global_num_tokens=[4, 6],
        local_attention_pairs=40,
        global_attention_pairs=[40, 70],
        sync_wait_seconds=0.001,
    )
    c.observe_dp_balance(stats)
    c.observe_dp_token_imbalance_ratio(stats)
    c.increment_realtime_spec_verify_calls(3)
    c.log_stats(SchedulerStats())


def _families(registry):
    return {f.name for f in registry.collect()}


class TestSlimPromMetrics(CustomTestCase):
    def test_slim_default_drops_heavy_keeps_the_rest(self):
        registry = prometheus_client.CollectorRegistry()
        with envs.SGLANG_FULL_PROM_METRICS.override(False):
            c = _collector(registry)
            _exercise(c)
        names = _families(registry)
        for n in _HEAVY:
            self.assertNotIn(n, names)
        for n in _KEPT:
            self.assertIn(n, names)

    def test_full_registers_heavy(self):
        registry = prometheus_client.CollectorRegistry()
        with envs.SGLANG_FULL_PROM_METRICS.override(True):
            c = _collector(registry)
            _exercise(c)
        names = _families(registry)
        for n in _HEAVY + _KEPT:
            self.assertIn(n, names)
        lines = prometheus_client.generate_latest(registry).decode()
        self.assertIn('sglang:per_stage_req_latency_seconds_count{', lines)

    def test_exposition_shrinks(self):
        sizes = {}
        for full in (False, True):
            registry = prometheus_client.CollectorRegistry()
            with envs.SGLANG_FULL_PROM_METRICS.override(full):
                c = _collector(registry)
                _exercise(c)
            sizes[full] = len(prometheus_client.generate_latest(registry))
        self.assertLess(sizes[False], sizes[True])


if __name__ == "__main__":
    unittest.main()
