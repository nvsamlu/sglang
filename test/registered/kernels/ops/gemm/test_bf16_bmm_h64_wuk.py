"""depk-1's F2a H=64 W_UK kernel (SGLANG_BMM_SMALL_M_H64): x[M, 64, 192] @ w[64, 192, 512] for 1..48 rows.

It replaces torch.bmm on the GLM-5.4 attention-TP1 / DEP decode W_UK. Its fp32 accumulation runs in another order
than cuBLAS, so against the stock bf16 bmm only rare 1-ulp differences are allowed (Q2), and against an fp32
reference it must be as close as the stock path is.
"""

import pytest
import torch

from sglang.kernels.ops.gemm import bf16_bmm_small_m as B
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

H, K, N = 64, 192, 512
ROWS = [1, 2, 8, 16, 24, 32, 48]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="needs SM90+",
)


def _inputs(m: int, seed: int):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    # W_UK as the model holds it: w[H, K, N] contiguous along K (w.transpose(1, 2) contiguous).
    w = (torch.randn(H, N, K, device=dev) * 0.05).to(torch.bfloat16).transpose(1, 2)
    x = (torch.randn(m, H, K, device=dev) * 0.5).to(torch.bfloat16)
    return x, w


def test_switch_and_row_range(monkeypatch):
    monkeypatch.delenv("SGLANG_BMM_SMALL_M_H64", raising=False)
    assert B.h64_warps(8, H, N, K) == 0
    monkeypatch.setenv("SGLANG_BMM_SMALL_M_H64", "4")
    assert B.h64_warps(8, H, N, K) == 4
    assert B.h64_warps(48, H, N, K) == 4
    assert B.h64_warps(49, H, N, K) == 0  # default SGLANG_BMM_SMALL_M_H64_MAX_ROWS 48
    assert B.h64_warps(8, 16, N, K) == 0  # other shapes keep their kernels
    monkeypatch.setenv("SGLANG_BMM_SMALL_M_H64", "1")
    assert B.h64_warps(8, H, N, K) == 8


@pytest.mark.parametrize("warps", ["4", "8"])
@pytest.mark.parametrize("m", ROWS)
def test_h64_wuk_matches_stock_bmm(m, warps, monkeypatch):
    monkeypatch.setenv("SGLANG_BMM_SMALL_M_H64", warps)
    x, w = _inputs(m, 2000 + m)
    assert B.can_use_bf16_bmm_small_m(x, w)
    out = B.bf16_bmm_small_m(x, w)
    torch.cuda.synchronize()

    stock = torch.bmm(x.transpose(0, 1), w).transpose(0, 1)  # the path it replaces
    ref = torch.einsum("mhk,hkn->mhn", x.float(), w.float())
    assert out.shape == (m, H, N) and out.dtype == torch.bfloat16

    # Q2: both accumulate the same bf16 products in fp32, in another order. The fp32 results differ by at most the
    # reorder bound K * 2^-24 * sum|x||w| (absolute: large next to an output that nearly cancels), and each is then
    # rounded to bf16 (one bf16 ulp of the output). Differences stay rare.
    diff = (out.float() - stock.float()).abs()
    mag = torch.maximum(out.float().abs(), stock.float().abs())
    ulp = torch.finfo(torch.bfloat16).eps * mag
    reorder = K * 2.0**-24 * torch.einsum("mhk,hkn->mhn", x.float().abs(), w.float().abs())
    tol = ulp * 1.0001 + reorder
    worst = int((diff - tol).argmax())
    assert bool((diff <= tol).all()), (
        float(diff.flatten()[worst]), float(tol.flatten()[worst]), float(stock.flatten()[worst]),
    )
    print(f"m={m} warps={warps}: differing {float((diff > 0).float().mean()):.5f}, max diff/ulp "
          f"{float((diff / ulp.clamp_min(1e-30)).max()):.2f}, max diff/tol {float((diff / tol).max()):.3f}")
    assert float((diff > 0).float().mean()) < 0.02

    # As close to fp32 as the stock path.
    err_new = (out.float() - ref).abs().max().item()
    err_stock = (stock.float() - ref).abs().max().item()
    assert err_new <= err_stock * 1.5 + 1e-6, (err_new, err_stock)


def test_h64_wuk_cuda_graph_replay(monkeypatch):
    monkeypatch.setenv("SGLANG_BMM_SMALL_M_H64", "4")
    x, w = _inputs(16, 3016)
    out = torch.empty((16, H, N), dtype=torch.bfloat16, device=x.device)
    B.bf16_bmm_small_m(x, w, out=out)  # compile + warm up outside the capture
    eager = out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        B.bf16_bmm_small_m(x, w, out=out)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    x.copy_(torch.randn_like(x.float()).to(torch.bfloat16))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, B.bf16_bmm_small_m(x, w))
