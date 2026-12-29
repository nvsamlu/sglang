"""hop-1's push AR shared-memory carveout (SGLANG_PUSH_AR_SMEM_CARVEOUT=100 = MaxShared): every bitwise check of
test_fused_all_reduce_push (1-shot and 2-shot push all-reduce with each epilogue, against the unfused path) with the
carveout attribute set at each push kernel's first launch. The value is read once per process, so it is set here at
import, before any push module loads; the torchrun children re-import this file and set it too.

Run with ``python <this file>``; it relaunches under torchrun on 4 GPUs.
"""

import os

os.environ["SGLANG_PUSH_AR_SMEM_CARVEOUT"] = "100"

from test_fused_all_reduce_push import *  # noqa: E402,F401,F403

from sglang.test.ci.ci_register import register_cuda_ci  # noqa: E402
from sglang.test.kernels.utils import multigpu_pytest_main  # noqa: E402

register_cuda_ci(est_time=120, stage="base-c", runner_config="4-gpu-b200")


def test_carveout_env_is_set():
    assert os.environ.get("SGLANG_PUSH_AR_SMEM_CARVEOUT") == "100"


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
