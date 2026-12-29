"""pfk-5 R1 v3 + rope fold (SGLANG_PFK5_GLUE bit 3): bitwise against the stock CP prefill query path.

1. Kernel: the joint q/k mrope kernel storing q as e4m3 into the merged query's rope half equals its own bf16 store
   cast the way mla_cast_fp8 casts (clamp to +-448, RNE), k is unchanged and the nope half is untouched; every rope mode,
   bf16 / fp32 caches, strided and contiguous q, k a strided 1-head slice of a latent row, (3, T) and expanded 1-D
   positions, T 4096..1.
2. Module: GLM-5.4's own rotary module (get_rope_wrapper on the checkpoint's rope_parameters, inlined below):
   forward_into_fp8 == the stock rot(positions, q_pe, k_pe) cast to e4m3, for 1-D and 2-D positions.
3. End to end with random W_UK: merged buffer + forward_into_fp8 + the CuTe W_UK GEMM (rope_done) == stock
   (rot -> bmm -> mla_cast_fp8), eager and on a CUDA-graph replay with fresh inputs.
Adapted from pfk-5's bench/mb_fold.py (campaign); the checkpoint-free parts only."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-small")

H, KN, R, KL = 64, 192, 64, 512
SEC = [8, 12, 12]
# GLM-5.4 text_config (zai-org/GLM-5.4 e123c58): rope_interleave true -> not neox.
ROPE = {"mrope_section": [8, 12, 12], "partial_rotary_factor": 1.0, "rope_theta": 8000000, "rope_type": "default"}
MAX_POS = 1048576


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs SM100 (GB300 / B200)")


def _ndiff(a, b):
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())


def _fp8_ref(x16):
    return x16.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def _make_qk(t, gen, big=True):
    q = torch.randn(t, H, KN + R, device="cuda", generator=gen) * 2.0
    lat = torch.randn(t, KL + R, device="cuda", generator=gen) * 2.0
    if big and t > 8:
        q[3] *= 40.0
        q[5, :, KN:] *= 300.0  # beyond e4m3's 448 after rotation: the satfinite path
        lat[4] *= 50.0
    return q.to(torch.bfloat16), lat.to(torch.bfloat16)


@pytest.mark.parametrize("cache_dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("interleaved,glm", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("neox", [False, True])
def test_mrope_e4m3_store_bitwise(cache_dt, interleaved, glm, neox):
    from sglang.kernels.ops.attention import rotary_triton as RT

    gen = torch.Generator(device="cuda")
    gen.manual_seed(11)
    axis_map = (torch.arange(R // 2, device="cuda") % 3).to(torch.int64) if glm else None
    cache = (torch.rand(8192, R, device="cuda", generator=gen) * 2 - 1).to(cache_dt)
    bad = []
    for t in (4096, 1000, 7, 1):
        for strided in (False, True):
            for pos1d in (False, True):
                q, lat = _make_qk(t, gen)
                qp = q[:, :, KN:] if strided else q[:, :, KN:].contiguous()
                kp = lat[:, KL:].unsqueeze(1)
                if pos1d:
                    pos = torch.randint(0, 8192, (t,), device="cuda", generator=gen).unsqueeze(0).expand(3, -1)
                else:
                    pos = torch.randint(0, 8192, (3, t), device="cuda", generator=gen)
                q16 = torch.empty(t, H, R, dtype=torch.bfloat16, device="cuda")
                k16 = torch.empty(t, 1, R, dtype=torch.bfloat16, device="cuda")
                k_f8path = torch.empty_like(k16)
                merged = torch.zeros(t, H, KL + R, dtype=torch.float8_e4m3fn, device="cuda")
                RT.triton_mrope_fused_into(qp, kp, q16, k16, cache, pos, SEC, R, interleaved, glm, neox, axis_map)
                RT.triton_mrope_fused_into(qp, kp, merged[:, :, KL:], k_f8path, cache, pos, SEC, R, interleaved, glm,
                                           neox, axis_map)
                torch.cuda.synchronize()
                n8 = _ndiff(_fp8_ref(q16), merged[:, :, KL:])
                nk = _ndiff(k16, k_f8path)
                nz = int((merged[:, :, :KL].view(torch.uint8) != 0).sum().item())
                if n8 or nk or nz:
                    bad.append((t, strided, pos1d, n8, nk, nz))
    assert not bad, f"(T, strided, pos1d, q e4m3 diff bytes, k diff bytes, nope bytes touched): {bad}"


@pytest.fixture(scope="module")
def rot():
    from sglang.srt.layers.rotary_embedding.factory import get_rope_wrapper

    dflt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        r = get_rope_wrapper(R, rotary_dim=R, max_position=MAX_POS, base=ROPE["rope_theta"], rope_scaling=ROPE,
                             is_neox_style=False, device="cuda")
    finally:
        torch.set_default_dtype(dflt)
    r = r.to("cuda") if hasattr(r, "to") else r
    assert hasattr(r, "forward_into_fp8"), type(r).__name__
    return r


def test_module_fold_bitwise(rot):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(12)
    bad = []
    for t in (4096, 2560, 130, 7, 1):
        for pos1d in (True, False):
            q, lat = _make_qk(t, gen)
            qp, kp = q[:, :, KN:], lat[:, KL:].unsqueeze(1)
            shape = (t,) if pos1d else (3, t)
            pos = torch.randint(0, 1 << 17, shape, device="cuda", generator=gen)
            # stock on copies taken first: both paths rotate k in place when it counts as contiguous (T = 1: the
            # (1, 1, 64) view of the latent row), else into a fresh key; then the served layout (strided views)
            qc, kc = qp.clone(), kp.clone()
            merged = torch.zeros(t, H, KL + R, dtype=torch.float8_e4m3fn, device="cuda")
            k_got = rot.forward_into_fp8(pos, qp, kp, merged[:, :, KL:])
            q_ref, k_ref = rot(pos, qc, kc)
            torch.cuda.synchronize()
            assert k_got is not None, f"forward_into_fp8 declined at T {t} pos1d {pos1d}"
            nq, nk = _ndiff(_fp8_ref(q_ref), merged[:, :, KL:]), _ndiff(k_ref, k_got)
            if nq or nk:
                bad.append((t, pos1d, nq, nk))
    assert not bad, f"(T, pos1d, q diff bytes, k diff bytes): {bad}"


def test_e2e_fold_vs_stock(rot):
    from sglang.kernels.ops.attention.mla_fp8_cast import mla_cast_fp8
    from sglang.kernels.ops.gemm import pfk5_glue as G

    gen = torch.Generator(device="cuda")
    gen.manual_seed(13)
    # W_UK as the model holds it: [H, 192, 512], K-contiguous (kv_b_proj rows per head, transposed).
    w_kc = (torch.randn(H, KL, KN, device="cuda", generator=gen) * 0.05).to(torch.bfloat16).transpose(1, 2)
    probe_q, _ = _make_qk(8, gen, big=False)
    if not G.wuk_cute_supported(probe_q[:, :, :KN], w_kc, probe_q[:, :, KN:]):
        pytest.skip("CuTe W_UK path not available on this build")
    k_dummy = torch.empty((1, KL), dtype=torch.float8_e4m3fn, device="cuda")
    kr_dummy = torch.empty((1, R), dtype=torch.float8_e4m3fn, device="cuda")

    def stock(qn, qp, kp, pos):
        qr, kr = rot(pos, qp, kp)
        qno = torch.bmm(qn.transpose(0, 1), w_kc).transpose(0, 1)
        return mla_cast_fp8(qno, qr, k_dummy, kr_dummy)[0], kr

    def fold(qn, qp, kp, pos):
        out = G.merged_q_buffer(qn, w_kc, R)
        kr = rot.forward_into_fp8(pos, qp, kp, out[:, :, KL:])
        return G.wuk_born_q_fp8_cute(qn, w_kc, qp, out=out, rope_done=True), kr

    bad = []
    for t in (4096, 2560, 1024, 130, 7, 1):
        q, lat = _make_qk(t, gen, big=False)
        pos = torch.randint(0, 1 << 17, (t,), device="cuda", generator=gen)
        q0, lat0 = q.clone(), lat.clone()  # the fold may rotate k in place (T = 1), as stock does
        got, kgot = fold(q[:, :, :KN], q[:, :, KN:], lat[:, KL:].unsqueeze(1), pos)
        ref, kref = stock(q0[:, :, :KN], q0[:, :, KN:].clone(), lat0[:, KL:].unsqueeze(1).clone(), pos)
        torch.cuda.synchronize()
        n = _ndiff(ref, got) + _ndiff(kref, kgot)
        # graph replay with fresh inputs
        qb, lb, pb = q.clone(), lat.clone(), pos.clone()
        outs = {}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fold(qb[:, :, :KN], qb[:, :, KN:], lb[:, KL:].unsqueeze(1), pb)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs["o"] = fold(qb[:, :, :KN], qb[:, :, KN:], lb[:, KL:].unsqueeze(1), pb)
        q2, l2 = _make_qk(t, gen, big=False)
        p2 = torch.randint(0, 1 << 17, (t,), device="cuda", generator=gen)
        qb.copy_(q2)
        lb.copy_(l2)
        pb.copy_(p2)
        g.replay()
        torch.cuda.synchronize()
        r2, k2 = stock(q2[:, :, :KN], q2[:, :, KN:].clone(), l2[:, KL:].unsqueeze(1).clone(), p2)
        n2 = _ndiff(r2, outs["o"][0]) + _ndiff(k2, outs["o"][1])
        del g
        if n or n2:
            bad.append((t, n, n2))
    assert not bad, f"(T, eager diff bytes, graph diff bytes): {bad}"
