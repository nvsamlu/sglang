"""Campaign CP4 prefill items at served long-context positions (131072 .. 1048575), bitwise and hashed, 1 GPU.

Served agentic prompts reach ~686k tokens; the items' own tests draw positions below 131072. Here every case draws
positions from [131072, 600000) and [600000, 1048576) plus the fixed points 131072 / 262143 / 686000 / 1048575, through
GLM-5.4's own rotary module (get_rope_wrapper on the checkpoint's rope_parameters, max_position 1048576):
1. pfk-5 R1 v3 rope fold (SGLANG_PFK5_GLUE bit 3): forward_into_fp8 (rotated q stored as e4m3 into the merged query)
   == stock rot() cast as mla_cast_fp8; and fold + CuTe W_UK (rope_done) == rot -> bmm -> mla_cast_fp8, eager and on
   a CUDA-graph replay with fresh long-position inputs. Skipped where the bundle has no fold.
2. pfk-5 R3a (SGLANG_PFK5_GLUE bit 2): the multi-row Hadamard on indexer-shaped rows (T x 32 heads x 128, rope half
   rotated at the long positions, and the 1-head key) == the stock launch, eager and graph.
Each case also compares sha256 of the two arms' output bytes and prints them (one line per case).
"""

import hashlib

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-small")

H, KN, R, KL = 64, 192, 64, 512
IH, ID = 32, 128  # DSA indexer heads, head dim (rope half R)
ROPE = {"mrope_section": [8, 12, 12], "partial_rotary_factor": 1.0, "rope_theta": 8000000, "rope_type": "default"}
MAX_POS = 1048576
RANGES = [(131072, 600000), (600000, MAX_POS)]
FIXED = [131072, 262143, 686000, MAX_POS - 1]
TS = (4096, 2560, 130, 7, 1)


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs SM100 (GB300 / B200)")


def _ndiff(a, b):
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())


def _sha(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _fp8_ref(x16):
    return x16.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def _positions(t, lo, hi, gen, pos1d):
    shape = (t,) if pos1d else (3, t)
    p = torch.randint(lo, hi, shape, device="cuda", generator=gen)
    fixed = torch.tensor([f for f in FIXED if lo <= f < hi], device="cuda", dtype=p.dtype)
    n = min(int(fixed.numel()), t)
    if n:
        if pos1d:
            p[:n] = fixed[:n]
        else:
            p[:, :n] = fixed[:n]
    return p


def _cases():
    for lo, hi in RANGES:
        for t in TS:
            for pos1d in (True, False):
                yield lo, hi, t, pos1d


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
    return r.to("cuda") if hasattr(r, "to") else r


def _make_qk(t, gen):
    q = (torch.randn(t, H, KN + R, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
    lat = (torch.randn(t, KL + R, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
    return q, lat


def test_fold_module_long_positions(rot):
    if not hasattr(rot, "forward_into_fp8"):
        pytest.skip("no pfk-5 rope fold in this build")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(21)
    bad = []
    for lo, hi, t, pos1d in _cases():
        q, lat = _make_qk(t, gen)
        qp, kp = q[:, :, KN:], lat[:, KL:].unsqueeze(1)
        pos = _positions(t, lo, hi, gen, pos1d)
        qc, kc = qp.clone(), kp.clone()
        merged = torch.zeros(t, H, KL + R, dtype=torch.float8_e4m3fn, device="cuda")
        k_got = rot.forward_into_fp8(pos, qp, kp, merged[:, :, KL:])
        q_ref, k_ref = rot(pos, qc, kc)
        torch.cuda.synchronize()
        assert k_got is not None, f"forward_into_fp8 declined at T {t} pos1d {pos1d}"
        q8 = _fp8_ref(q_ref)
        hs = (_sha(q8, k_ref), _sha(merged[:, :, KL:], k_got))
        print(f"fold-module [{lo},{hi}) T {t} pos1d {pos1d}: stock {hs[0]} fold {hs[1]}")
        nq, nk = _ndiff(q8, merged[:, :, KL:]), _ndiff(k_ref, k_got)
        nz = int((merged[:, :, :KL].view(torch.uint8) != 0).sum().item())
        if nq or nk or nz or hs[0] != hs[1]:
            bad.append((lo, t, pos1d, nq, nk, nz))
    assert not bad, f"(range lo, T, pos1d, q diff bytes, k diff bytes, nope bytes touched): {bad}"


def test_fold_e2e_long_positions(rot):
    if not hasattr(rot, "forward_into_fp8"):
        pytest.skip("no pfk-5 rope fold in this build")
    from sglang.kernels.ops.attention.mla_fp8_cast import mla_cast_fp8
    from sglang.kernels.ops.gemm import pfk5_glue as G

    gen = torch.Generator(device="cuda")
    gen.manual_seed(22)
    w_kc = (torch.randn(H, KL, KN, device="cuda", generator=gen) * 0.05).to(torch.bfloat16).transpose(1, 2)
    probe_q, _ = _make_qk(8, gen)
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
    for lo, hi, t, pos1d in _cases():
        q, lat = _make_qk(t, gen)
        pos = _positions(t, lo, hi, gen, pos1d)
        q0, lat0 = q.clone(), lat.clone()
        got, kgot = fold(q[:, :, :KN], q[:, :, KN:], lat[:, KL:].unsqueeze(1), pos)
        ref, kref = stock(q0[:, :, :KN], q0[:, :, KN:].clone(), lat0[:, KL:].unsqueeze(1).clone(), pos)
        torch.cuda.synchronize()
        hs = (_sha(ref, kref), _sha(got, kgot))
        n = _ndiff(ref, got) + _ndiff(kref, kgot) + int(hs[0] != hs[1])
        n2 = 0
        if t in (4096, 7):  # graph replay with fresh long-position inputs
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
            q2, l2 = _make_qk(t, gen)
            p2 = _positions(t, lo, hi, gen, pos1d)
            qb.copy_(q2)
            lb.copy_(l2)
            pb.copy_(p2)
            g.replay()
            torch.cuda.synchronize()
            r2, k2 = stock(q2[:, :, :KN], q2[:, :, KN:].clone(), l2[:, KL:].unsqueeze(1).clone(), p2)
            n2 = _ndiff(r2, outs["o"][0]) + _ndiff(k2, outs["o"][1])
            del g
        print(f"fold-e2e [{lo},{hi}) T {t} pos1d {pos1d}: stock {hs[0]} fold {hs[1]} graph diff {n2}")
        if n or n2:
            bad.append((lo, t, pos1d, n, n2))
    assert not bad, f"(range lo, T, pos1d, eager diff, graph diff): {bad}"


def test_hadamard_rows_long_positions(rot):
    from sglang.kernels.ops.gemm import pfk5_glue
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    if not hasattr(pfk5_glue, "set_glue_mask"):
        pytest.skip("no pfk-5 glue in this build")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(23)
    before = pfk5_glue.set_glue_mask(0)
    bad = []
    try:
        for lo, hi, t, pos1d in _cases():
            # indexer-shaped rows: [rope half | nope half], the rope half rotated at the long positions
            q = (torch.randn(t, IH, ID, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
            k = (torch.randn(t, 1, ID, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
            pos = _positions(t, lo, hi, gen, pos1d)
            # clones: at T = 1 a .contiguous() slice is the row itself and rot() rotates it in place
            qr, kr = rot(pos, q[:, :, :R].clone(), k[:, :, :R].clone())
            q[:, :, :R] = qr.view(t, IH, R)
            k[:, :, :R] = kr.view(t, 1, R)
            xq, xk = q, k.view(t, ID)
            scale = ID ** -0.5
            pfk5_glue.set_glue_mask(0)
            sq, sk = hadamard_transform(xq, scale=scale), hadamard_transform(xk, scale=scale)
            pfk5_glue.set_glue_mask(4)
            c0 = pfk5_glue.CALLS.get("had_rows", 0)
            mq, mk = hadamard_transform(xq, scale=scale), hadamard_transform(xk, scale=scale)
            engaged = pfk5_glue.CALLS.get("had_rows", 0) - c0
            # graph replay of the bit-2 path on fresh rows
            xb = xq.clone()
            outs = {}
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    hadamard_transform(xb, scale=scale)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outs["o"] = hadamard_transform(xb, scale=scale)
            x2 = (torch.randn(t, IH, ID, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
            x2[:, :, :R] = rot(pos, x2[:, :, :R].clone(), k[:, :, :R].clone())[0].view(t, IH, R)
            xb.copy_(x2)
            g.replay()
            torch.cuda.synchronize()
            pfk5_glue.set_glue_mask(0)
            r2 = hadamard_transform(x2, scale=scale)
            torch.cuda.synchronize()
            del g
            hs = (_sha(sq, sk), _sha(mq, mk))
            n2 = _ndiff(r2, outs["o"])
            print(f"had-rows [{lo},{hi}) T {t} pos1d {pos1d}: stock {hs[0]} rows {hs[1]} graph diff {n2} "
                  f"engaged {engaged}")
            n = _ndiff(sq, mq) + _ndiff(sk, mk) + int(hs[0] != hs[1])
            if n or n2 or engaged != 2:
                bad.append((lo, t, pos1d, n, n2, engaged))
    finally:
        pfk5_glue.set_glue_mask(before)
    assert not bad, f"(range lo, T, pos1d, eager diff, graph diff, had_rows calls (want 2)): {bad}"
