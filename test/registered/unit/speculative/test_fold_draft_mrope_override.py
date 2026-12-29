"""SGLANG_OPT_FOLD_DRAFT_MROPE_ADD: unset follows the SGLANG_DFTD GLUE bit, "1" turns the
greedy top-1 draft finalize's MRoPE fold on, and an explicit "0" turns it off even under GLUE."""

import unittest
from unittest.mock import patch

from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.utils import dftd_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _resolve(env_value):
    v = (env_value or "").strip().lower()
    return patch.multiple(
        eagle_worker_v2,
        _FOLD_DRAFT_MROPE_ADD_ENV=v,
        _FOLD_DRAFT_MROPE_ADD=v in ("1", "true", "yes"),
        _FOLD_DRAFT_MROPE_ADD_OFF=v in ("0", "false", "no"),
    )


class TestFoldDraftMropeOverride(CustomTestCase):
    def setUp(self):
        self._old = dftd_flags.get()

    def tearDown(self):
        dftd_flags.set_flags(self._old)

    def _check(self, env_value, glue, want):
        dftd_flags.set_flags(dftd_flags.GLUE if glue else 0)
        with _resolve(env_value):
            self.assertIs(eagle_worker_v2._fold_draft_mrope_add(), want, (env_value, glue))

    def test_unset_follows_glue(self):
        self._check(None, glue=False, want=False)
        self._check(None, glue=True, want=True)

    def test_explicit_on(self):
        self._check("1", glue=False, want=True)
        self._check("true", glue=True, want=True)

    def test_explicit_off_wins_over_glue(self):
        self._check("0", glue=True, want=False)
        self._check("false", glue=True, want=False)
        self._check("0", glue=False, want=False)

    def test_module_default_matches_environment(self):
        import os

        v = os.environ.get("SGLANG_OPT_FOLD_DRAFT_MROPE_ADD", "").strip().lower()
        self.assertEqual(eagle_worker_v2._FOLD_DRAFT_MROPE_ADD, v in ("1", "true", "yes"))
        self.assertEqual(eagle_worker_v2._FOLD_DRAFT_MROPE_ADD_OFF, v in ("0", "false", "no"))


if __name__ == "__main__":
    unittest.main()
