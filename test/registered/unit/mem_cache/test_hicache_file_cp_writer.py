"""HiCacheFile under attention CP keys every page by its CP rank, so each CP
rank of a rank-replicated MLA model needs its own writer; otherwise ranks 1..
never find their keys and the MIN-reduced prefetch hit is 0."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _config(rank, *, cp_size=4, tp_size=4, **kwargs):
    return HiCacheStorageConfig(
        tp_rank=rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=rank % cp_size,
        attn_cp_size=cp_size,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="glm",
        **kwargs,
    )


def _elect(config, backend, attn_tp_rank=0):
    with mock.patch(
        "sglang.srt.managers.cache_controller.get_parallel",
        return_value=SimpleNamespace(attn_tp_rank=attn_tp_rank),
    ):
        HiCacheController._elect_file_cp_writers(config, backend)
    return config


class TestHiCacheFileCPWriter(unittest.TestCase):
    def test_every_cp_rank_writes_its_own_file_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            keys = set()
            for rank in range(4):
                config = _elect(_config(rank), "file")
                self.assertTrue(config.is_storage_writer, rank)
                backend = HiCacheFile(config, file_path=directory)
                key = backend._get_suffixed_key("page")
                self.assertIn(f"_cp{rank}_4", key)
                keys.add(key)
            self.assertEqual(len(keys), 4)

    def test_one_writer_per_cp_rank_with_attention_tp(self):
        # CP2 x attention TP2: replicas within a CP rank share its keys.
        for attn_tp_rank in (0, 1):
            config = _elect(_config(0, cp_size=2), "file", attn_tp_rank)
            self.assertEqual(config.is_storage_writer, attn_tp_rank == 0)

    def test_other_backends_and_layouts_keep_their_writer(self):
        # Mooncake keys carry no CP rank: TP rank 0 stays the only writer.
        for rank in range(4):
            config = _elect(_config(rank), "mooncake")
            self.assertIsNone(config.storage_writer_override)
            self.assertEqual(config.is_storage_writer, rank == 0)
        # No CP: unchanged.
        config = _elect(_config(1, cp_size=1), "file")
        self.assertIsNone(config.storage_writer_override)
        self.assertFalse(config.is_storage_writer)
        # An existing election (page-interleaved, striped) wins.
        config = _elect(_config(1, storage_writer_override=False), "file")
        self.assertFalse(config.is_storage_writer)
        # Unified keys drop the CP suffix and keep CP rank 0 as writer.
        config = _elect(_config(1, unified_suffixes=["c0"]), "file")
        self.assertIsNone(config.storage_writer_override)
        self.assertFalse(config.is_storage_writer)


if __name__ == "__main__":
    unittest.main()
