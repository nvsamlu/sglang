"""dep-1's W_UV bmm with fused MXFP8 quant for 9..32 rows (SGLANG_BMM_MXFP8_MT_MAX_ROWS).

GLM-5.4 attention-TP1 shape: H=64 heads, K=512 (kv_lora), N=256 (v_head) -> o_proj input
[M, 16384] MXFP8 with swizzled ue8m0 scales. Per row and 32-column group, the multi-tile
kernel runs the <= 8-row kernel's math, so it must match that kernel on 8-row slices
bit for bit; against the stock path (torch.bmm + mxfp8_quantize_swizzled, a different bf16
accumulation order) only rare 1-ulp differences are allowed (Q2).
"""

import os

import pytest
import torch

os.environ.setdefault("SGLANG_BMM_MXFP8_MT_MAX_ROWS", "32")

from sglang.kernels.ops.gemm import bf16_bmm_small_m as B  # noqa: E402
from sglang.test.ci.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

H, K, N = 64, 512, 256
COLS = H * N
ROWS = [12, 16, 18, 24, 30, 32]


def _sw_off(r, c, ncb):
    return ((r // 128) * ncb + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)


def _scales_of(buf, m):
    ncb = (COLS // 32 + 3) // 4
    b = buf.view(torch.uint8).reshape(-1).cpu()
    idx = torch.tensor([[_sw_off(r, c, ncb) for c in range(COLS // 32)] for r in range(m)])
    return b[idx]


@pytest.fixture(autouse=True)
def _mt_rows(monkeypatch):
    monkeypatch.setattr(B, "_MXFP8_MT_MAX_ROWS", 32)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="needs SM90+",
)


@pytest.mark.parametrize("m", ROWS)
def test_mt_matches_8row_kernel_and_stock(m):
    from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
        mxfp8_quantize_swizzled,
    )

    torch.manual_seed(1000 + m)
    dev = torch.device("cuda")
    w = (torch.randn(H, N, K, device=dev) * 0.05).to(torch.bfloat16).transpose(1, 2)
    x = (torch.randn(m, H, K, device=dev) * 0.5).to(torch.bfloat16)
    assert B.can_use_bf16_bmm_small_m_mxfp8(x, w)
    q_n, s_n = B.bf16_bmm_small_m_mxfp8(x, w)
    qn = q_n.view(torch.uint8)[:m].cpu()
    sn = _scales_of(s_n, m)

    q_parts, s_parts = [], []
    for r0 in range(0, m, 8):
        xi = x[r0 : r0 + 8]
        q8, s8 = B.bf16_bmm_small_m_mxfp8(xi, w)
        q_parts.append(q8.view(torch.uint8)[: xi.shape[0]].cpu())
        s_parts.append(_scales_of(s8, xi.shape[0]))
    q_mis = int((torch.cat(q_parts) != qn).sum())
    s_mis = int((torch.cat(s_parts) != sn).sum())

    y = torch.bmm(x.transpose(0, 1), w).transpose(0, 1).reshape(m, COLS)
    q_s, s_s = mxfp8_quantize_swizzled(y)
    q_frac = float((q_s.view(torch.uint8)[:m].cpu() != qn).float().mean())
    s_frac = float((_scales_of(s_s, m) != sn).float().mean())
    print(
        f"BMM_MXFP8_MT m={m}: vs_8row q_mismatch={q_mis} scale_mismatch={s_mis}; "
        f"vs_stock q_frac={q_frac:.2e} scale_frac={s_frac:.2e}"
    )
    assert q_mis == 0 and s_mis == 0
    assert q_frac <= 1e-4 and s_frac <= 1e-4
