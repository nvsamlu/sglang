"""The fused sigmoid top-k + MegaMoE pre-dispatch under EPLB static dispatch: with a
logical -> physical map it writes exactly map[ids] where it wrote ids without one,
and every other buffer byte is unchanged; a captured graph reads the map at replay
(EPLB rebalances it in place)."""

import unittest

import torch

from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

H = 6144
P = 512


def _inputs(m, score_dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn(m, 256, generator=g, device="cuda").to(score_dtype)
    bias = torch.randn(256, generator=g, device="cuda") * 0.1
    x = torch.randn(m, H, generator=g, device="cuda").to(torch.bfloat16)
    return scores, bias, x


def _buffers():
    return (
        torch.full((P, H), 7, dtype=torch.int8, device="cuda").view(torch.float8_e4m3fn),
        torch.full((P, H // 128), 3, dtype=torch.int32, device="cuda"),
        torch.full((P, 8), 5, dtype=torch.int64, device="cuda"),
        torch.full((P, 8), 9.0, dtype=torch.float32, device="cuda"),
    )


def _run(scores, bias, x, bufs, live=None, l2p=None):
    fused.sigmoid_topk_mega_pre_dispatch(
        scores,
        bias,
        x,
        *bufs,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_scale=False,
        topk_weight_scale=2.5,
        num_token_non_padded=live,
        logical_to_physical=l2p,
    )


@unittest.skipUnless(torch.cuda.is_available() and fused.available(), "needs CUDA + the JIT kernel")
class TestFusedRouteLogicalToPhysical(CustomTestCase):
    def _check(self, m, score_dtype, map_dtype, live_n):
        scores, bias, x = _inputs(m, score_dtype, seed=m * 7 + (live_n or 0))
        live = None if live_n is None else torch.tensor([live_n], dtype=torch.int32, device="cuda")
        g = torch.Generator(device="cpu").manual_seed(m + 11)
        l2p = torch.randperm(256, generator=g).to(map_dtype).cuda()
        ref, got = _buffers(), _buffers()
        _run(scores, bias, x, ref, live)
        _run(scores, bias, x, got, live, l2p)
        torch.cuda.synchronize()
        ids = ref[2]
        want = torch.where(ids >= 0, l2p.to(torch.int64)[ids.clamp(min=0)], ids)
        self.assertTrue(torch.equal(got[2], want), f"topk ids m={m} {score_dtype} {map_dtype} live={live_n}")
        for i, name in ((0, "x"), (1, "x_sf"), (3, "weights")):
            a, b = ref[i], got[i]
            if a.dtype == torch.float8_e4m3fn:
                a, b = a.view(torch.int8), b.view(torch.int8)
            self.assertTrue(torch.equal(a, b), f"{name} differs m={m}")
        if live_n is not None:
            self.assertTrue(bool((got[2][live_n:m] == -1).all()))

    def test_map_matches_static_dispatch(self):
        for m in (1, 8, 13, 64, 300):
            for score_dtype in (torch.float32, torch.bfloat16):
                for map_dtype in (torch.int32, torch.int64):
                    self._check(m, score_dtype, map_dtype, None)
        self._check(64, torch.float32, torch.int64, 50)
        self._check(13, torch.bfloat16, torch.int32, 1)

    def test_graph_reads_the_map_at_replay(self):
        m = 16
        scores, bias, x = _inputs(m, torch.float32, seed=5)
        l2p = torch.arange(256, dtype=torch.int64, device="cuda")
        bufs = _buffers()
        _run(scores, bias, x, bufs, None, l2p)  # warm the JIT module
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            _run(scores, bias, x, bufs, None, l2p)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        torch.cuda.synchronize()
        ids = bufs[2][:m].clone()
        perm = torch.randperm(256, generator=torch.Generator(device="cpu").manual_seed(3)).cuda()
        l2p.copy_(perm)  # a rebalance rewrites the map in place
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(bufs[2][:m], perm[ids]))


if __name__ == "__main__":
    unittest.main()
