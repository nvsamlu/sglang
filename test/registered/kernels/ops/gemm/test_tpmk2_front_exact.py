"""tpmk-2 M1 front (SGLANG_GLM54_MEGA_FRONT=2): sgl-nvidia-mega's persistent FrontTc == the stock TP front chain,
bitwise, on real GLM-5.4 layer weights, 1 GPU.

Lifted from the exactness block of tpmk-2's benchmark/bench_tpmk2_front.py (sgl-nvidia-mega 94677a1, the commit whose
persist/front_tc.py is the served one). The stock chain is the served TP decode front: qkv_a mxfp8_small_m_gemm ->
fused_dual_rmsnorm_mxfp8_g32 -> FlashInfer cute-dsl q_b -> bf16_bmm_small_m_with_decode_prep (W_UK + MRoPE + KV
store). FrontRunner is built and packed with the served defaults (glm_loop_front_binding._tpmk_runner/_tpmk_blob).
Per (heads, rows, position range): three eager calls (both Lamport phases) compare q_a|kv_a|k_pe, the published
q_nope, q_pe, q_nope_out and the stored KV rows bitwise; then a CUDA-graph capture is replayed on fresh inputs
(hidden, positions, KV locs copied into the captured buffers) against a fresh stock reference. Positions are drawn
from [1000, 60000) and from the served long range [131072, 1048576) with fixed points 131072 / 262143 / 686000 /
1048575 (the cos/sin table spans 1M positions, as the checkpoint's max_position).

Needs SM100, the bundle's sgl-nvidia-mega with persist/front_tc.py, and the checkpoint (SGLANG_TEST_GLM54_MODEL,
default /model); skips otherwise.
"""

import json
import os
import types

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=420, stage="base-b-kernel-unit", runner_config="1-gpu-small")

H, QA, KVA, ROPE, NOPE, QKH, KVL, VD = 6144, 2048, 512, 64, 192, 256, 512, 256
LAYER = 30
MAX_POS = 1048576
FIXED = [131072, 262143, 686000, MAX_POS - 1]
RANGES = {"short": (1000, 60000), "long": (131072, MAX_POS)}
ROWS = (1, 5, 8, 12, 16)
HEADS = (8, 4)  # TP8 and TP16 ranks
MODEL = os.environ.get("SGLANG_TEST_GLM54_MODEL", "/model")
EPS = 1e-5


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs SM100 (GB300 / B200)")


def _front_tc():
    try:
        from sgl_nvidia_mega.glm5_4.sm103.persist import front_tc
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no tpmk-2 front in this sgl-nvidia-mega: {e!r}"[:200])
    return front_tc


def _load_layer(heads, dev):
    from safetensors import safe_open

    index = os.path.join(MODEL, "model.safetensors.index.json")
    if not os.path.exists(index):
        pytest.skip(f"GLM-5.4 checkpoint not mounted at {MODEL}")
    wm = json.load(open(index))["weight_map"]
    pre = f"model.language_model.layers.{LAYER}."

    def get(k):
        with safe_open(os.path.join(MODEL, wm[pre + k]), "pt") as h:
            return h.get_tensor(pre + k).to(dev)

    def deq(w, s):
        return w.view(torch.float8_e4m3fn).float() * torch.exp2(s.view(torch.uint8).float() - 127).repeat_interleave(
            32, -1)

    d = {}
    d["w1"] = torch.cat([get("self_attn.q_a_proj.weight"), get("self_attn.kv_a_proj_with_mqa.weight")]).contiguous()
    d["s1"] = torch.cat([get("self_attn.q_a_proj.weight_scale_inv"),
                         get("self_attn.kv_a_proj_with_mqa.weight_scale_inv")]).view(torch.uint8).contiguous()
    nq = heads * QKH
    d["w3"] = get("self_attn.q_b_proj.weight")[:nq].contiguous()
    d["s3"] = get("self_attn.q_b_proj.weight_scale_inv")[:nq].view(torch.uint8).contiguous()
    kvb = get("self_attn.kv_b_proj.weight")
    if kvb.dtype != torch.bfloat16:
        kvb = deq(kvb, get("self_attn.kv_b_proj.weight_scale_inv"))
    kvb = kvb.view(64, NOPE + VD, KVL)[:heads]
    d["w_kc"] = kvb[:, :NOPE].to(torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2)
    d["w_kc_rm"] = kvb[:, :NOPE].to(torch.bfloat16).contiguous()
    d["gq"] = get("self_attn.q_a_layernorm.weight").to(torch.bfloat16)
    d["gk"] = get("self_attn.kv_a_layernorm.weight").to(torch.bfloat16)
    return d


@pytest.fixture(scope="module")
def rope():
    dev = torch.device("cuda")
    inv = 8e6 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    ang = torch.arange(MAX_POS, dtype=torch.float64)[:, None] * inv[None]
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).to(torch.bfloat16).to(dev)
    del ang
    axis = [0] * 8 + [1] * 12 + [2] * 12
    bits = sum(ax << (2 * j) for j, ax in enumerate(axis))
    axis_bits = bits - ((bits >> 63) << 64)
    rot = types.SimpleNamespace(cos_sin_cache=cos_sin, _fp8_concat_axis_bits=axis_bits,
                                _match_cos_sin_cache_dtype=lambda t: None)
    return cos_sin, axis_bits, rot


_LAYERS = {}


def _setup(heads):
    st = _LAYERS.get(heads)
    if st is None:
        FT = _front_tc()
        from flashinfer import block_scale_interleave

        dev = torch.device("cuda")
        W = _load_layer(heads, dev)
        s1_sw = block_scale_interleave(W["s1"]).contiguous()
        s3_sw = block_scale_interleave(W["s3"]).contiguous()
        runner = FT.FrontRunner(dev, heads)
        blobs = FT.FrontRunner.pack(W["w1"].view(torch.uint8), s1_sw, W["w3"].view(torch.uint8), W["s3"],
                                    W["w_kc_rm"])
        st = (FT, W, s1_sw, s3_sw, runner, blobs)
        _LAYERS[heads] = st
    return st


def _positions(rows, lo, hi, gen):
    p = torch.randint(lo, hi, (3, rows), generator=gen, dtype=torch.int64)
    fixed = [f for f in FIXED if lo <= f < hi][:rows]
    for j, f in enumerate(fixed):
        p[:, j] = f
    return p


@pytest.mark.parametrize("prange", list(RANGES))
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("heads", HEADS)
def test_front_tc_bitwise(heads, rows, prange, rope):
    from flashinfer import mxfp8_quantize
    from flashinfer.autotuner import autotune

    from sglang.kernels.ops.gemm.bf16_bmm_small_m import bf16_bmm_small_m_with_decode_prep
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import select_mxfp8_small_m_config
    from sglang.kernels.ops.layernorm.norm import fused_dual_rmsnorm_mxfp8_g32
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_blockscaled_linear

    cos_sin, axis_bits, rot = rope
    FT, W, s1_sw, s3_sw, runner, blobs = _setup(heads)
    dev = torch.device("cuda")
    lo, hi = RANGES[prange]
    gen = torch.Generator(device="cpu").manual_seed(7 + 131 * rows + 7919 * heads + (1 if prange == "long" else 0))
    slots = 4096

    def inputs():
        hid = torch.randn(rows, H, generator=gen).to(torch.bfloat16).to(dev)
        x8, xs = mxfp8_quantize(hid, is_sf_swizzled_layout=True, alignment=32)
        pos = _positions(rows, lo, hi, gen).to(dev)
        loc = torch.randperm(slots, generator=gen)[:rows].to(torch.int64).to(dev)
        return x8, xs.view(torch.uint8).contiguous(), pos, loc

    x8, xs, positions, loc = inputs()
    kv_s = torch.zeros(slots, 1, 576, dtype=torch.uint8, device=dev)
    kv_f = torch.zeros(slots, 576, dtype=torch.uint8, device=dev)
    k_out = torch.empty(rows, KVA, dtype=torch.bfloat16, device=dev)
    cfg_a = select_mxfp8_small_m_config(rows, W["w1"].shape[0], W["w1"].shape[1])

    def stock():
        qkv = mxfp8_small_m_gemm_sm100(x8, xs, W["w1"], s1_sw, tok=cfg_a[0], stages=cfg_a[1], split_k=cfg_a[2],
                                       push_reduce=True)
        qf, qsf = fused_dual_rmsnorm_mxfp8_g32(qkv[:, :QA], W["gq"], None, EPS, qkv[:, QA:QA + KVA], W["gk"], k_out,
                                               EPS, skip_q_out=True)
        q = flashinfer_mxfp8_blockscaled_linear(qf, W["w3"], s3_sw, input_scale=qsf, output_dtype=torch.bfloat16,
                                                backend="cute-dsl")
        qv = q.view(rows, heads, QKH)
        q_pe_rot = torch.empty(qv[..., NOPE:].shape, dtype=q.dtype, device=dev)
        kv_s.zero_()
        qn = bf16_bmm_small_m_with_decode_prep(
            qv[..., :NOPE], W["w_kc"], kv_buffer=kv_s, loc=loc, k_nope=k_out, k_rope=qkv[:, QA + KVA:],
            q_rope=qv[..., NOPE:], q_out=q_pe_rot, rotary_emb=rot, positions=positions, skip_loc=-1)
        return {"qkv": qkv.clone(), "q": q.clone(), "q_nope_out": qn.clone(), "q_pe": q_pe_rot.clone(),
                "kv": kv_s[loc, 0].clone()}

    with autotune(True):
        stock()
    torch.cuda.synchronize()
    ref = stock()
    torch.cuda.synchronize()

    qno = torch.zeros(rows, heads, KVL, dtype=torch.bfloat16, device=dev)
    qpe = torch.zeros(rows, heads, ROPE, dtype=torch.bfloat16, device=dev)

    def front():
        runner.run(blobs, x8, xs, rows, W["gq"], W["gk"], EPS, EPS, kv_f, 576, loc, -1, positions, cos_sin,
                   axis_bits, qno, qpe)

    def clear():
        kv_f.zero_()
        qno.zero_()
        qpe.zero_()

    bad = []
    phases = set()
    for it in range(3):
        ph = runner.phase()
        phases.add(ph)
        clear()
        front()
        torch.cuda.synchronize()
        qab = runner.qab[ph].view(torch.bfloat16).view(16, QA + KVA + ROPE)[:rows]
        qnb = runner.qnb[ph].view(torch.bfloat16).view(16, heads, NOPE)[:rows]
        rq = ref["q"].view(rows, heads, QKH)
        checks = {"qkv": torch.equal(qab, ref["qkv"]), "q_nope_pub": torch.equal(qnb, rq[..., :NOPE]),
                  "q_pe": torch.equal(qpe, ref["q_pe"]), "q_nope_out": torch.equal(qno, ref["q_nope_out"]),
                  "kv": torch.equal(kv_f[loc], ref["kv"])}
        bad += [f"eager call {it} phase {ph}: {k}" for k, ok in checks.items() if not ok]
    assert phases == {0, 1}, f"three calls did not cover both Lamport phases: {phases}"

    # CUDA graph: capture once, replay on fresh inputs copied into the captured buffers.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        front()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            front()
    torch.cuda.synchronize()
    for rep in range(2):
        nx8, nxs, npos, nloc = inputs()
        x8.copy_(nx8)
        xs.copy_(nxs)
        positions.copy_(npos)
        loc.copy_(nloc)
        ref = stock()
        clear()
        g.replay()
        torch.cuda.synchronize()
        checks = {"q_pe": torch.equal(qpe, ref["q_pe"]), "q_nope_out": torch.equal(qno, ref["q_nope_out"]),
                  "kv": torch.equal(kv_f[loc], ref["kv"])}
        bad += [f"graph replay {rep}: {k}" for k, ok in checks.items() if not ok]
    print(f"[tpmk2-front] heads {heads} rows {rows} {prange} positions "
          f"{int(positions.min())}..{int(positions.max())}: {'bitwise' if not bad else bad}")
    assert not bad, bad


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", "-s"]))
