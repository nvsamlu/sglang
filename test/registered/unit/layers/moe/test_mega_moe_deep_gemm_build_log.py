"""The one-time MegaMoE log names the DeepGEMM build: distribution version, package dir and the git blob hash
of the sm100 MegaMoE kernel header (what tells the stock header from a campaign one such as s1)."""

import hashlib
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import mega_moe

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDeepGemmBuildLog(CustomTestCase):
    def test_names_version_path_and_header_blob(self):
        with tempfile.TemporaryDirectory() as root:
            pkg = os.path.join(root, "deep_gemm")
            impls = os.path.join(pkg, "include", "deep_gemm", "impls")
            os.makedirs(impls)
            data = b"// header\n"
            with open(os.path.join(impls, "sm100_fp8_fp4_mega_moe_inference.cuh"), "wb") as f:
                f.write(data)
            fake = types.ModuleType("deep_gemm")
            fake.__file__ = os.path.join(pkg, "__init__.py")
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()[:12]
            mega_moe.log_deep_gemm_build.cache_clear()
            with patch.dict(sys.modules, {"deep_gemm": fake}), patch(
                "importlib.metadata.version", return_value="0.3.0+gabc"
            ):
                msg = mega_moe.log_deep_gemm_build()
            mega_moe.log_deep_gemm_build.cache_clear()
        self.assertIn("deep_gemm 0.3.0+gabc", msg)
        self.assertIn(pkg, msg)
        self.assertIn(f"header blob {blob}", msg)


if __name__ == "__main__":
    unittest.main()
