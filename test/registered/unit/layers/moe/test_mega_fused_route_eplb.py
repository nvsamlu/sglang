"""Under --enable-eplb, GLM-5's fused MegaMoE route stays on only where it is bitwise the
unfused chain: EPLB's ``stat`` recorder with the load counted in-kernel, and static
dispatch (one [256] map, applied by the kernel); anything else takes the unfused route."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _info(algorithm="static", m=None, gate_maps=None):
    return SimpleNamespace(
        ep_dispatch_algorithm=algorithm,
        partial_logical_to_rank_dispatch_physical_map=(
            torch.arange(256, dtype=torch.int32) if m is None else m
        ),
        mega_gate_maps=gate_maps,
    )


def _exec(mode):
    return SimpleNamespace(moe=SimpleNamespace(expert_distribution_recorder_mode=mode))


class TestFusedRouteEplb(CustomTestCase):
    def test_static_map_is_handed_to_the_kernel(self):
        info = _info()
        self.assertIs(mega_moe._fused_route_logical_to_physical(info), info.partial_logical_to_rank_dispatch_physical_map)
        info64 = _info(m=torch.arange(256, dtype=torch.int64))
        self.assertIsNotNone(mega_moe._fused_route_logical_to_physical(info64))

    def test_other_dispatch_takes_the_unfused_route(self):
        for info in (
            _info("dynamic"),
            _info("lp"),
            _info("fake"),
            _info(gate_maps=(torch.zeros(1),)),
            _info(m=torch.arange(128, dtype=torch.int32)),
            _info(m=torch.arange(512, dtype=torch.int32)[::2]),
            _info(m=torch.arange(256, dtype=torch.float32)),
            SimpleNamespace(ep_dispatch_algorithm="static", partial_logical_to_rank_dispatch_physical_map=None),
        ):
            self.assertIsNone(mega_moe._fused_route_logical_to_physical(info), info)

    def test_env_off_restores_the_unfused_route(self):
        with envs.SGLANG_OPT_MEGA_FUSED_ROUTE_EPLB.override(False):
            self.assertIsNone(mega_moe._fused_route_logical_to_physical(_info()))

    def test_recorder(self):
        moe = SimpleNamespace()
        cases = [
            (None, True, True, True),  # no recorder: always
            ("stat", True, True, True),  # EPLB, load counted in-kernel
            ("stat", False, True, False),  # router-side count needed
            ("stat", True, False, False),  # env off
            ("per_token", True, True, False),  # detailed dumps need the router's ids
            ("per_pass", True, True, False),
        ]
        for mode, in_kernel, env_on, want in cases:
            with (
                patch("sglang.srt.runtime_context.get_exec", return_value=_exec(mode)),
                patch.object(mega_moe, "_eplb_counted_in_kernel", return_value=in_kernel),
                envs.SGLANG_OPT_MEGA_FUSED_ROUTE_EPLB.override(env_on),
            ):
                self.assertEqual(mega_moe._recorder_allows_fused_route(moe), want, (mode, in_kernel, env_on))


if __name__ == "__main__":
    unittest.main()
