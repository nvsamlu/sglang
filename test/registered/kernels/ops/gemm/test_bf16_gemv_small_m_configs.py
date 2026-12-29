"""bf16_gemv_small_m: every (num_warps, rows_per_warp) launch shape gives bitwise the same
output (each row still sums lane-sequentially over K, then one warp tree), so the tile
table is free to retune. Prints cold-HBM graph timings of every shape for the GLM-5.4
LM-head shards (TP16 9680 x 6144, TP8 19360 x 6144) to pick it."""

import itertools
import unittest

import torch

from sglang.kernels.ops.gemm.bf16_gemv_small_m import (
    bf16_gemv_small_m,
    gemv_small_m_config,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

K = 6144
SHAPES = ((9680, K), (19360, K))
WARPS = (1, 2, 4, 8, 16)
ROWS = (1, 2, 3, 4)


def _configs(n):
    return [(w, r) for w, r in itertools.product(WARPS, ROWS) if n % (w * r) == 0]


def _cold_graph_us(fn_for, copies, iters=24, reps=5):
    """Mean us per call in one CUDA graph cycling over weight copies (cold HBM)."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for i in range(len(copies)):
            fn_for(i)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(iters):
            fn_for(i % len(copies))
    graph.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3 / iters)
    return best


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "SM100-family only",
)
class TestBf16GemvSmallMConfigs(CustomTestCase):
    def test_every_launch_shape_is_bitwise_and_timed(self):
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 128 << 20)
        for n, k in SHAPES:
            g = torch.Generator(device="cuda").manual_seed(n)
            x = torch.randn(1, k, generator=g, device="cuda").to(torch.bfloat16)
            w = (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
            default = gemv_small_m_config(1, n, k)
            ref = bf16_gemv_small_m(x, w, out_dtype=torch.float32)
            torch.testing.assert_close(
                ref, x.float() @ w.float().t(), rtol=1e-3, atol=1e-3
            )
            num_copies = max(2, -(-3 * l2 // w.nbytes))
            copies = [w] + [w.clone() for _ in range(num_copies - 1)]
            out = torch.empty(1, n, dtype=torch.float32, device="cuda")
            rows = []
            for cfg in _configs(n):
                got = bf16_gemv_small_m(x, w, out_dtype=torch.float32, config=cfg)
                self.assertTrue(torch.equal(got, ref), f"N={n} config {cfg} not bitwise")
                us = _cold_graph_us(
                    lambda i, c=cfg: bf16_gemv_small_m(x, copies[i], out=out, config=c),
                    copies,
                )
                rows.append((us, cfg))
            rows.sort()
            print(f"\nN={n} K={k} default {default} weight {w.nbytes / 1e6:.1f} MB, {num_copies} copies")
            for us, cfg in rows:
                tag = " <- default" if cfg == default else ""
                print(f"  warps {cfg[0]:2d} rows {cfg[1]}  CTAs {n // (cfg[0] * cfg[1]):6d}  {us:7.2f} us  "
                      f"{w.nbytes / us / 1e6:5.2f} TB/s{tag}")
            del copies


if __name__ == "__main__":
    unittest.main()
