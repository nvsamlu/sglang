"""Small-M MXFP8 GEMM split-K reduce: st.async push into the leader CTA vs the cluster-barrier DSM pull.

The push reduce (split-K 2..4, tok <= 16) sums the peers' fp32 partials in the pull reduce's order (r = 1, 2, ..),
so the bf16 output must match the pull kernel bit for bit, at every row count of the config and for padded N.
Shapes: GLM-5.4 qkv_a (N 2624, K 6144, split-K 4) and o_proj at TP8 / TP16 (N 6144, K 2048 / 1024, split-K 2).
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs SM100 / SM103",
)

CASES = [
    # (n, k, tok, stages, split_k)
    (2624, 6144, 8, 8, 4),
    (2624, 6144, 16, 8, 4),
    (6144, 2048, 8, 8, 2),
    (6144, 2048, 16, 8, 2),
    (6144, 1024, 8, 8, 2),
    (1024, 2048, 8, 4, 4),
    (2048, 2048, 16, 4, 4),
]


def _operands(m, n, k, seed):
    from flashinfer import block_scale_interleave, mxfp8_quantize

    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device("cuda")
    x = torch.randn(m, k, generator=g).to(torch.bfloat16).to(dev)
    w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16).to(dev)
    x8, xs = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    w8, ws = mxfp8_quantize(w, is_sf_swizzled_layout=False, alignment=32)
    ws_sw = block_scale_interleave(ws.view(torch.uint8).reshape(n, k // 32))
    return x8, xs.view(torch.uint8).contiguous(), w8.contiguous(), ws_sw.contiguous()


@pytest.mark.parametrize("n,k,tok,stages,split_k", CASES)
def test_push_reduce_matches_pull_bitwise(n, k, tok, stages, split_k):
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100

    for m in sorted({1, tok // 2 + 1, tok}):
        x8, xs, w8, ws = _operands(m, n, k, seed=1000 * tok + m)
        kw = dict(tok=tok, stages=stages, split_k=split_k)
        out_push = mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, push_reduce=True, **kw)
        out_pull = mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, push_reduce=False, **kw)
        torch.cuda.synchronize()
        assert torch.isfinite(out_push.float()).all()
        assert torch.equal(out_push, out_pull), (m, n, k, tok, stages, split_k)
        # repeat: the push path is deterministic
        again = mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, push_reduce=True, **kw)
        torch.cuda.synchronize()
        assert torch.equal(again, out_push)


@pytest.mark.parametrize("n,k,tok,stages,split_k", CASES[:2])
def test_push_reduce_cuda_graph(n, k, tok, stages, split_k):
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100

    m = tok
    x8, xs, w8, ws = _operands(m, n, k, seed=7)
    kw = dict(tok=tok, stages=stages, split_k=split_k)
    ref = mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, push_reduce=False, **kw)
    out = torch.empty_like(ref)
    mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, out, push_reduce=True, **kw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for _ in range(3):
                mxfp8_small_m_gemm_sm100(x8, xs, w8, ws, out, push_reduce=True, **kw)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_push_reduce_env_gate(monkeypatch):
    """SGLANG_MXFP8_SMALL_M_PUSH_REDUCE: "1" / "0" force push / pull; "auto" pushes at attention tensor-parallel size
    >= 16 (TP16, not DEP16 / DEP32 whose attention TP is 1) and, outside a server (no TP group), takes the kernel
    default (push)."""
    import types

    import sglang.srt.distributed.parallel_state as ps
    import sglang.srt.runtime_context as rc
    from sglang.kernels.ops.gemm import mxfp8_small_m_gemm_sm100 as mod
    from sglang.srt.environ import envs

    field = envs.SGLANG_MXFP8_SMALL_M_PUSH_REDUCE
    for value, want in (("1", True), ("0", False), ("auto", True)):
        with field.override(value):
            assert mod.default_push_reduce() is want, value
    monkeypatch.setattr(ps, "model_parallel_is_initialized", lambda: True)
    # (TP world size, attention TP size): TP2 / TP4 / TP8 / TP16, DEP4 / DEP16 / DEP32 (attention DP), TP32 with attention DP 2
    for world, attn_tp, want in ((2, 2, False), (4, 4, False), (8, 8, False), (16, 16, True), (4, 1, True), (16, 1, True), (32, 1, True), (32, 16, True)):
        monkeypatch.setattr(ps, "get_tensor_model_parallel_world_size", lambda world=world: world)
        monkeypatch.setattr(rc, "get_parallel", lambda attn_tp=attn_tp: types.SimpleNamespace(attn_tp_size=attn_tp))
        with field.override("auto"):
            assert mod.default_push_reduce() is want, (world, attn_tp)
        with field.override("1"):
            assert mod.default_push_reduce() is True, (world, attn_tp)
        with field.override("0"):
            assert mod.default_push_reduce() is False, (world, attn_tp)
