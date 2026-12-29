"""GLM LoopLM q_b norm fold (SGLANG_GLM_LOOP_QB_NORM_FOLD) vs the stock dual-norm path, bit for bit.

q: mxfp8_small_m_gemm_rmsnorm_sm100 (q_a RMSNorm + MXFP8 1x32 quant in q_b's prologue) must equal
fused_dual_rmsnorm_mxfp8_g32's q operand fed to mxfp8_small_m_gemm_sm100 with the same (tok, stages, split_k).
kv: bf16_bmm_small_m_with_decode_prep(k_weight=...) on the raw kv_a must store the same e4m3 KV rows (and the same
q_nope / rotated q_pe) as the stock launch on dual_rmsnorm's normed k. The q_a / kv_a rows are strided views of one
[M, 2624] qkv_a output, as in the server.
served q_b: the stock server runs q_b on FlashInfer's cute-dsl MXFP8 GEMM, not the small-M kernel, so the fold's q_b
output differs from the served one by fp32 K-accumulation order only (Q2, at most one bf16 rounding step per element);
this is the fold's only non-bitwise op in the server.
"""

import types

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs SM100 / SM103",
)

QA, KVA, ROPE, NOPE, QKH, KVL = 2048, 512, 64, 192, 256, 512
EPS = 1e-6


def _qkv(m, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    qkv = (torch.randn(m, QA + KVA + ROPE, generator=g) * 2.0).to(torch.bfloat16).cuda()
    gq = (1.0 + 0.1 * torch.randn(QA, generator=g)).to(torch.bfloat16).cuda()
    gk = (1.0 + 0.1 * torch.randn(KVA, generator=g)).to(torch.bfloat16).cuda()
    return qkv, gq, gk


def _weight(n, k, seed):
    from flashinfer import block_scale_interleave, mxfp8_quantize

    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16).cuda()
    w8, ws = mxfp8_quantize(w, is_sf_swizzled_layout=False, alignment=32)
    return w8.contiguous(), block_scale_interleave(ws.view(torch.uint8).reshape(n, k // 32)).contiguous()


def _dual_norm(qkv, gq, gk):
    from sglang.kernels.ops.layernorm.norm import fused_dual_rmsnorm_mxfp8_g32

    k_out = torch.empty(qkv.shape[0], KVA, dtype=torch.bfloat16, device=qkv.device)
    q8, qsf = fused_dual_rmsnorm_mxfp8_g32(
        qkv[:, :QA], gq, None, EPS, qkv[:, QA : QA + KVA], gk, k_out, EPS, skip_q_out=True
    )
    return q8, qsf, k_out


@pytest.mark.parametrize("n", [1024, 2048])
@pytest.mark.parametrize("m", [1, 4, 6, 8, 9, 12, 16])
def test_fold_q_b_matches_dual_norm_small_m(n, m):
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_rmsnorm_sm100 import (
        can_use,
        mxfp8_small_m_gemm_rmsnorm_sm100,
    )
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100

    qkv, gq, gk = _qkv(m, seed=100 + m)
    w8, ws = _weight(n, QA, seed=n)
    cfg = can_use(qkv[:, :QA], gq, w8)
    assert cfg is not None
    q8, qsf, _ = _dual_norm(qkv, gq, gk)
    ref = mxfp8_small_m_gemm_sm100(q8, qsf, w8, ws, tok=cfg[0], stages=cfg[1], split_k=cfg[2])
    out = mxfp8_small_m_gemm_rmsnorm_sm100(qkv[:, :QA], gq, EPS, w8, ws, config=cfg)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, ref), (m, n, cfg)
    for alt in ((cfg[0], 8, 2),):  # the other split-K: same operand, own accumulation order
        out2 = mxfp8_small_m_gemm_rmsnorm_sm100(qkv[:, :QA], gq, EPS, w8, ws, config=alt)
        ref2 = mxfp8_small_m_gemm_sm100(q8, qsf, w8, ws, tok=alt[0], stages=alt[1], split_k=alt[2])
        torch.cuda.synchronize()
        assert torch.equal(out2, ref2), (m, n, alt)


@pytest.mark.parametrize("n", [1024, 2048])
@pytest.mark.parametrize("m", [1, 4, 6, 8, 12, 16])
def test_fold_q_b_vs_served_cute_dsl(n, m):
    """The served q_b without the fold: the dual-norm MXFP8 operand through flashinfer_mxfp8_blockscaled_linear
    (backend cute-dsl, the server's mxfp8 dense backend; N 1024 / 2048 at K 2048 is outside the small-M tables, so it
    runs FlashInfer's cute-dsl MXFP8 GEMM, autotuned per M bucket in the server). The fold runs q_b as the small-M
    tcgen05 split-K kernel instead. The operand is bitwise (test above), so the only in-server difference is q_b's fp32
    K-accumulation order (Q2): every element may flip by at most one bf16 rounding step (plus a small absolute floor
    for cancelling sums). The fraction of bitwise-equal elements is printed."""
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_rmsnorm_sm100 import (
        can_use,
        mxfp8_small_m_gemm_rmsnorm_sm100,
    )
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import (
        can_use_mxfp8_small_m_gemm_sm100,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_mxfp8_blockscaled_linear,
    )

    qkv, gq, gk = _qkv(m, seed=300 + m)
    w8, ws = _weight(n, QA, seed=n + 7)
    cfg = can_use(qkv[:, :QA], gq, w8)
    assert cfg is not None
    q8, qsf, _ = _dual_norm(qkv, gq, gk)
    # the served linear would take the small-M kernel if its tables covered q_b; they do not, so it is cute-dsl
    assert can_use_mxfp8_small_m_gemm_sm100(q8, qsf, w8, ws) is None, (m, n)
    served = flashinfer_mxfp8_blockscaled_linear(
        q8, w8, ws, input_scale=qsf, output_dtype=torch.bfloat16, backend="cute-dsl"
    )
    out = mxfp8_small_m_gemm_rmsnorm_sm100(qkv[:, :QA], gq, EPS, w8, ws, config=cfg)
    torch.cuda.synchronize()
    a, b = out.float(), served.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = (a - b).abs()
    # one bf16 step at the larger magnitude: 2^(floor(log2|x|) - 7)
    mag = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)
    floor_abs = 1e-3 * b.pow(2).mean().sqrt()
    bad = diff > ulp + floor_abs
    eq = (out == served).float().mean().item()
    print(f"q_b fold vs served cute-dsl m={m} n={n} cfg={cfg}: bitwise {eq:.4f}, max|d| {diff.max().item():.3g}, "
          f"max|d|/ulp {(diff / ulp).max().item():.2f}")
    assert not bad.any(), (m, n, cfg, diff.max().item(), int(bad.sum()))


def _rot(dev):
    p = 65536
    inv = 8e6 ** (-torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
    ang = torch.arange(p, dtype=torch.float64)[:, None] * inv[None]
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).to(torch.bfloat16).to(dev)
    axis = [0] * 8 + [1] * 12 + [2] * 12
    bits = sum(ax << (2 * j) for j, ax in enumerate(axis))
    return types.SimpleNamespace(
        cos_sin_cache=cos_sin,
        _fp8_concat_axis_bits=bits - ((bits >> 63) << 64),
        _match_cos_sin_cache_dtype=lambda t: None,
    )


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("m", [1, 6, 8, 12, 16])
def test_fold_kv_norm_in_decode_prep(heads, m):
    from sglang.kernels.ops.gemm.bf16_bmm_small_m import bf16_bmm_small_m_with_decode_prep

    dev = torch.device("cuda")
    qkv, gq, gk = _qkv(m, seed=200 + m)
    _, _, k_out = _dual_norm(qkv, gq, gk)
    g = torch.Generator(device="cpu").manual_seed(heads)
    q = (torch.randn(m, heads, QKH, generator=g)).to(torch.bfloat16).to(dev)
    # MLA's w_kc: a [H, NOPE, KVL] view of a contiguous [H, KVL, NOPE] weight
    w_kc = (torch.randn(heads, KVL, NOPE, generator=g) * 0.05).to(torch.bfloat16).to(dev).transpose(1, 2)
    positions = torch.randint(1000, 60000, (3, m), generator=g, dtype=torch.int64).to(dev)
    slots = 1024
    loc = torch.randperm(slots, generator=g)[:m].to(torch.int64).to(dev)
    rot = _rot(dev)

    def run(k_nope, **kw):
        kv = torch.zeros(slots, 1, 576, dtype=torch.uint8, device=dev)
        q_pe = q[..., NOPE:]
        q_pe_rot = torch.empty(q_pe.shape, dtype=q_pe.dtype, device=dev)
        qn = bf16_bmm_small_m_with_decode_prep(
            q[..., :NOPE], w_kc, kv_buffer=kv, loc=loc, k_nope=k_nope, k_rope=qkv[:, QA + KVA :],
            q_rope=q_pe, q_out=q_pe_rot, rotary_emb=rot, positions=positions, skip_loc=-1, **kw,
        )
        torch.cuda.synchronize()
        return kv, qn, q_pe_rot

    kv_ref, qn_ref, qr_ref = run(k_out)
    kv, qn, qr = run(qkv[:, QA : QA + KVA], k_weight=gk, k_eps=EPS)
    assert torch.equal(kv, kv_ref), (heads, m)
    assert torch.equal(qn, qn_ref)
    assert torch.equal(qr, qr_ref)
