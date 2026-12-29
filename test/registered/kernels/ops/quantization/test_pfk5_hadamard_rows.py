"""pfk-5 R3a (SGLANG_PFK5_GLUE bit 2): the multi-row Hadamard launch (8 rows per CTA) against the stock
one-row-per-CTA launch, bitwise.

Per case (16-bit power-of-two rows of 8..256 elements, the DSA indexer's q / k rotation is 128): the bit-2 output
equals the stock output byte for byte in eager mode, a CUDA-graph replay of the bit-2 path on fresh data equals the
stock eager result, and the had_rows counter moves only when bit 2 is set. Sizes outside the multi-row range and
fp32 rows fall back to the stock module. Adapted from pfk-5's bench/mb_had.py (campaign)."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# (rows, dim, dtype): batch tails (1, 7, 1001, 4099 rows), dims 32..256, bf16 and fp16, a non-power-of-two dim that
# pads to 128 (120), and the served CP4 chunk shapes (4096 and 2560 tokens x 32 indexer heads).
CASES = [
    (4096 * 32, 128, torch.bfloat16),
    (2560 * 32, 128, torch.bfloat16),
    (4096, 128, torch.bfloat16),
    (512 * 32, 128, torch.bfloat16),
    (1001, 128, torch.bfloat16),
    (7, 128, torch.bfloat16),
    (1, 128, torch.bfloat16),
    (4099, 64, torch.bfloat16),
    (4099, 256, torch.bfloat16),
    (333, 32, torch.bfloat16),
    (77, 8, torch.bfloat16),
    (4096, 128, torch.float16),
    (300, 120, torch.bfloat16),
]


def _supported():
    return torch.cuda.is_available()


def _graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def _ndiff(a, b):
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())


@pytest.fixture
def glue():
    from sglang.kernels.ops.gemm import pfk5_glue

    before = pfk5_glue.set_glue_mask(0)
    yield pfk5_glue
    pfk5_glue.set_glue_mask(before)


@pytest.mark.skipif(not _supported(), reason="needs CUDA")
@pytest.mark.parametrize("rows,dim,dtype", CASES)
def test_rows_launch_bitwise(glue, rows, dim, dtype):
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    gen = torch.Generator(device="cuda")
    gen.manual_seed(7 + rows + dim)
    x = torch.randn(rows, dim, device="cuda", generator=gen) * 2.0
    if rows > 8:
        x[3] *= 300.0
        x[5] *= 1e-4
        x[:, 1] *= 50.0
    x = x.to(dtype)
    inputs = [("contig", x)]
    if dim == 128 and dtype == torch.bfloat16 and rows % 32 == 0:
        big = torch.randn(rows // 32, 32, 256, device="cuda", generator=gen).to(dtype)
        inputs.append(("view3d", big[..., :128]))
    scale = dim**-0.5
    for name, xx in inputs:
        glue.set_glue_mask(0)
        n0 = glue.CALLS["had_rows"]
        ref = hadamard_transform(xx, scale=scale)
        assert glue.CALLS["had_rows"] == n0, "stock path counted a multi-row launch"
        glue.set_glue_mask(4)
        got = hadamard_transform(xx, scale=scale)
        torch.cuda.synchronize()
        assert glue.CALLS["had_rows"] == n0 + 1, "bit 2 did not take the multi-row launch"
        assert _ndiff(ref, got) == 0, f"{name}: multi-row launch differs from stock"
        # graph replay of the bit-2 path on fresh data
        buf = xx.clone()
        outs = {}
        g = _graph_of(lambda: outs.__setitem__("o", hadamard_transform(buf, scale=scale)))
        x2 = (torch.randn(buf.shape, device="cuda", generator=gen) * 3.0).to(dtype)
        buf.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        glue.set_glue_mask(0)
        ref2 = hadamard_transform(x2, scale=scale)
        assert _ndiff(ref2, outs["o"]) == 0, f"{name}: graph replay differs from stock eager"
        del g


@pytest.mark.skipif(not _supported(), reason="needs CUDA")
def test_out_of_range_falls_back(glue):
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    glue.set_glue_mask(4)
    n0 = glue.CALLS["had_rows"]
    # 512 elements (> 256) and fp32 rows keep the stock launch.
    hadamard_transform(torch.randn(64, 512, device="cuda", dtype=torch.bfloat16), scale=1.0)
    hadamard_transform(torch.randn(64, 128, device="cuda", dtype=torch.float32), scale=1.0)
    torch.cuda.synchronize()
    assert glue.CALLS["had_rows"] == n0


def test_glue_value_bits(glue):
    glue.set_glue_mask(7)
    assert glue.glue_value() == 7 and glue.glue_mask() == 3
    glue.set_glue_mask(4 | (2 << 4))
    assert glue.glue_value() & 4 and glue.glue_mask() == 0 and glue.sm_margin() == 16
