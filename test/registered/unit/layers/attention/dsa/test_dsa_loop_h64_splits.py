"""CPU checks of the SM103 h64 decode split table and its SGLANG_GLM_LOOP_H64_SPLITS
override: ascending rows, splits a cluster can hold, every row count up to the kernel's
bound covered, and the override replacing the table below its last bound only."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_IMAGE_TABLE = "12:9:128:2,16:6:128:2,24:5:64:4,32:4:64:4,72:2:128:2"


def _pick(table, rows):
    return next(c for c in table if rows <= c[0])[1:]


class TestH64Splits(CustomTestCase):
    def test_default_table_shape(self):
        for table in (dsa_loop.FUSED_H64_SPLITS, dsa_loop.FUSED_H64_SPLITS_SM107):
            bounds = [r[0] for r in table]
            self.assertEqual(bounds, sorted(set(bounds)))
            for _, splits, tile_keys, stages in table:
                self.assertTrue(1 <= splits <= 16)
                self.assertIn(tile_keys, (64, 128))
                self.assertGreaterEqual(stages, 1)
        self.assertEqual(dsa_loop.FUSED_H64_SPLITS[-1][0], 256)

    def test_default_picks(self):
        if os.environ.get("SGLANG_GLM_LOOP_H64_SPLITS"):
            self.skipTest("table overridden in this environment")
        table = dsa_loop.FUSED_H64_SPLITS
        self.assertEqual(_pick(table, 6), (9, 128, 2))
        self.assertEqual(_pick(table, 14), (9, 128, 2))
        self.assertEqual(_pick(table, 18), (6, 128, 2))
        self.assertEqual(_pick(table, 24), (4, 128, 2))
        self.assertEqual(_pick(table, 36), (4, 128, 2))
        self.assertEqual(_pick(table, 42), (3, 128, 2))
        self.assertEqual(_pick(table, 48), (2, 128, 2))
        self.assertEqual(_pick(table, 200), (2, 128, 2))

    def test_override_restores_image_table(self):
        with patch.dict(os.environ, {"SGLANG_GLM_LOOP_H64_SPLITS": _IMAGE_TABLE}):
            table = dsa_loop._depk_h64_splits_override(dsa_loop.FUSED_H64_SPLITS)
        self.assertEqual(
            table[:5],
            ((12, 9, 128, 2), (16, 6, 128, 2), (24, 5, 64, 4), (32, 4, 64, 4), (72, 2, 128, 2)),
        )
        self.assertEqual(table[5:], tuple(r for r in dsa_loop.FUSED_H64_SPLITS if r[0] > 72))

    def test_override_unset_or_malformed(self):
        with patch.dict(os.environ, {"SGLANG_GLM_LOOP_H64_SPLITS": ""}):
            self.assertIs(
                dsa_loop._depk_h64_splits_override(dsa_loop.FUSED_H64_SPLITS),
                dsa_loop.FUSED_H64_SPLITS,
            )
        for spec in ("12:9:128", "24:5:64:4,12:9:128:2"):
            with self.subTest(spec=spec), patch.dict(
                os.environ, {"SGLANG_GLM_LOOP_H64_SPLITS": spec}
            ):
                with self.assertRaises(ValueError):
                    dsa_loop._depk_h64_splits_override(dsa_loop.FUSED_H64_SPLITS)


if __name__ == "__main__":
    unittest.main()
