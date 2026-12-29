"""GLM-5.4 DEP decode front, q half, one launch (depk-3 R3): q_a RMSNorm -> MXFP8, q_b_proj, W_UK absorb, MRoPE,
e4m3 q [rows, 64, 576] and the e4m3 KV row write. Replaces fused_dual_rmsnorm_mxfp8_g32 + q_b_proj + the W_UK bmm +
set_mla_kv_concat_q_fp8 on the attention-TP1 path (64 local heads). See jit/csrc/attention/glm54_front_qb_sm100.cuh.

Bench / A-B only so far (no engine hook).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


# fused mode: `qkv` receives the normalized q_lora (bf16, columns [0, 2048)) when write_qkv, not the raw qkv_a output
QKV_OUT_IS_QLORA = True


def pre_units_for(tok: int) -> int:
    """q_b ring units issued before the q_b operand is on its way (measured best: kTok 16 -> 8, kTok 32 -> 6)."""
    return 8 if tok == 16 else 6


def tok_for(rows: int) -> int:
    return 16 if rows <= 16 else 32


def stages_for(tok: int) -> int:
    return 10 if tok == 16 else 8


@cache_once
def _jit_module(tok: int, stages: int) -> Module:
    args = make_cpp_args(tok, stages, is_arch_support_pdl())
    return load_jit(
        "glm54_front_qb_sm100",
        *args,
        cuda_files=["attention/glm54_front_qb_sm100.cuh"],
        cuda_wrappers=[
            ("run", f"glm54_front_qb<{args}>"),
            ("bench_spin", "glm54_front_bench_spin"),
            ("bench_stamp", "glm54_front_bench_stamp"),
            ("l2_prefetch", "glm54_front_l2_prefetch"),
        ],
    )


def pack_wuk(w_kc: torch.Tensor) -> torch.Tensor:
    """w_kc [64, 192, 512] bf16 (any strides) -> K-major [64 * 512, 192] (latent rows, nope contiguous)."""
    assert w_kc.shape == (64, 192, 512) and w_kc.dtype == torch.bfloat16
    return w_kc.transpose(1, 2).contiguous().view(64 * 512, 192)


def glm54_front_qb(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    wqb: torch.Tensor,
    wqb_sf_swizzled: torch.Tensor,
    wuk_packed: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    kv_buffer: torch.Tensor,
    q_out: torch.Tensor,
    *,
    eps_q: float,
    eps_k: float,
    axis_bits: int,
    skip_loc: int = -1,
    dbg_qb: Optional[torch.Tensor] = None,
    tok: Optional[int] = None,
    stages: Optional[int] = None,
    probe_ptr: int = 0,
    pre_units: Optional[int] = None,
    l2pf: int = 0,
    fuse_a: Optional[dict] = None,
    write_qkv: bool = True,
) -> torch.Tensor:
    """qkv [rows, 2624] bf16 (row stride free); wqb [16384, 2048] e4m3 with 128x4-swizzled UE8M0 scales; wuk_packed
    from pack_wuk; cos_sin [P, 64] bf16; positions [3, >= rows] int64; loc [rows] int64; kv_buffer [slots, 576]
    uint8/e4m3 (row stride % 16 == 0); q_out [rows, 64, 576] e4m3 (written)."""
    rows = qkv.shape[0]
    tok = tok or tok_for(rows)
    stages = stages or stages_for(tok)
    if pre_units is None:
        pre_units = pre_units_for(tok) if fuse_a is not None else 1000
    if dbg_qb is None:
        dbg_qb = torch.empty(0, dtype=torch.bfloat16, device=qkv.device)
    if fuse_a is None:
        e8 = torch.empty(0, dtype=torch.uint8, device=qkv.device)
        fa = [e8.view(torch.float8_e4m3fn), e8, e8.view(torch.float8_e4m3fn), e8,
              torch.empty(0, dtype=torch.float32, device=qkv.device), torch.empty(0, dtype=torch.int32, device=qkv.device)]
    else:
        fa = [fuse_a["x"].view(torch.float8_e4m3fn), fuse_a["x_sf"].view(torch.uint8).reshape(-1),
              fuse_a["w_qkv"].view(torch.float8_e4m3fn), fuse_a["w_qkv_sf"].view(torch.uint8).reshape(-1),
              fuse_a["part"], fuse_a["cnt"]]
    _jit_module(tok, stages).run(
        qkv,
        q_norm_w,
        kv_norm_w,
        wqb.view(torch.float8_e4m3fn),
        wqb_sf_swizzled.view(torch.uint8).reshape(-1),
        wuk_packed,
        cos_sin,
        positions,
        loc,
        kv_buffer.view(torch.uint8),
        q_out.view(torch.uint8),
        dbg_qb,
        int(axis_bits),
        int(skip_loc),
        float(eps_q),
        float(eps_k),
        int(probe_ptr),
        int(pre_units),
        0 if write_qkv else 4,
        *fa,
    )
    return q_out


def front_workspace(device, tok: int = 32):
    """Fused qkv_a workspace, zeroed once and reused by every launch: split-K partials, the q_b B operand image
    (MXFP8, SMEM byte layout) and its scales (fp32-typed storage), and the self-resetting counters."""
    return {"part": torch.zeros(126 * tok * 128 + (tok * 2048 + 16 * 512) // 4, dtype=torch.float32, device=device),
            "cnt": torch.zeros(32, dtype=torch.int32, device=device)}


def glm54_front_full(x, x_sf, w_qkv, w_qkv_sf_swizzled, qkv_out, ws, *args, **kw):
    """Fused front after the input norm: qkv_a (MXFP8 x [rows, 6144] with its 128x4 scales) + everything
    glm54_front_qb does; qkv_out [rows, 2624] bf16 receives qkv_a's output. `ws` from front_workspace."""
    kw["fuse_a"] = {"x": x, "x_sf": x_sf, "w_qkv": w_qkv, "w_qkv_sf": w_qkv_sf_swizzled,
                    "part": ws["part"], "cnt": ws["cnt"]}
    return glm54_front_qb(qkv_out, *args, **kw)


_PF_ANCHOR = {}


def l2_prefetch(tensors, *, ctas: int = 152, chunk: int = 32768) -> None:
    """PDL-launched L2 prefetch of up to 6 weight tensors (whole storage, 16-B multiples), after the predecessor."""
    assert 1 <= len(tensors) <= 6
    dev = tensors[0].device
    if dev not in _PF_ANCHOR:
        _PF_ANCHOR[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
    args = []
    for t in list(tensors) + [None] * (6 - len(tensors)):
        if t is None:
            args += [0, 0]
        else:
            args += [int(t.data_ptr()), int(t.numel() * t.element_size()) & ~15]
    _jit_module(16, stages_for(16)).l2_prefetch(_PF_ANCHOR[dev], *args, int(ctas), int(chunk))
