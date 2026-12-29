"""pfk-5 glue fusions for the GLM-5.4 CP prefill MLA (SGLANG_PFK5_GLUE, default off).

Two bf16 batched GEMMs (one program per (row block, N block, head)) whose epilogues produce the fp8 operand the next
kernel consumes, so the bf16 GEMM output never round-trips through HBM:

* ``wuk_born_q_fp8``: ``q_out[t, h, :N] = e4m3(bf16(q_nope[t, h, :K] @ w_kc[h]))`` and
  ``q_out[t, h, N:] = e4m3(q_rope[t, h, :])`` -- the absorbed W_UK bmm (cuBLAS) + ``mla_cast_fp8`` pair.
* ``wuv_bmm_mxfp8``: ``(data, scales) = mxfp8_quantize_swizzled(bf16(attn[t, h, :K] @ w_vc[h]).flatten)`` -- the
  W_UV bmm + the o_proj input quantization (FlashInfer's 128x4 swizzled UE8M0 scales), returned for
  ``Mxfp8SwizzledInput``.

Rounding contract (both): fp32 accumulator -> bf16 (RNE, the stock bmm's output rounding) -> the stock consumer's
math on those bf16 values: an unscaled fp32 -> e4m3 RNE satfinite cast (mla_cast_fp8), or the MXFP8 block-32 amax,
UE8M0 round-up scale and x * 2^-e -> e4m3 RNE satfinite (mxfp8_quantize_swizzled_v32). The MMA accumulates K in
order in fp32 (tcgen05 K steps); any difference vs cuBLAS can only come from accumulation order (Q2). Measured on
GB300 (real kv_b_proj weights, T 1..4096, eager and CUDA graph): bitwise equal to the stock pairs.

The engine uses the v2 kernels (``*_tma``: persistent, host TMA descriptors, warp-specialized). Engine switch:
SGLANG_PFK5_GLUE bit mask (1: R1 born-fp8 q on the CP prefill path, 2: R2 W_UV + MXFP8 into o_proj on extend,
4: multi-row Hadamard launch, 8 (with 1): R1's GEMM as the CuTe DSL 2-CTA GEMM + a rope-cast kernel), default 0; the set_internal_state key ``pfk5_glue`` changes it at runtime and recaptures the graphs.
"""

from __future__ import annotations

import os
import struct
from collections import Counter
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# 1/448 as the fp32 constant `1.0f / 448.0f` of the stock CUDA kernel.
_INV448_F32 = struct.unpack("<f", struct.pack("<f", 1.0 / 448.0))[0]

# SGLANG_PFK5_GLUE / set_internal_state pfk5_glue value: bits 0-1 enable R1 / R2, bit 2 the multi-row Hadamard
# launch (kernels/ops/quantization/hadamard.py, the DSA indexer's q / k rotation); bits 4-7 = SMs left free by the
# persistent kernels, in units of 8 (room for kernels of other streams, e.g. CP all-gathers, to start alongside).
_VALUE = int(os.environ.get("SGLANG_PFK5_GLUE", "0") or 0)
# Python-side call counts (captured graphs count once per capture, eager calls once per call).
CALLS: Counter = Counter()


def glue_mask() -> int:
    return _VALUE & 3


def glue_value() -> int:
    """The whole value: bits 0-1 R1/R2, bit 2 multi-row Hadamard launch, bit 3 R1 via CuTe, bits 4-7 free SMs / 8."""
    return _VALUE


def sm_margin() -> int:
    return 8 * ((_VALUE >> 4) & 15)


def set_glue_mask(value: int) -> int:
    global _VALUE
    before, _VALUE = _VALUE, int(value)
    return before


def _progs(tiles: int, device) -> int:
    return max(1, min(tiles, _num_sms(device) - sm_margin()))


def _tma_ok(t: torch.Tensor) -> bool:
    es = t.element_size()
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all((st * es) % 16 == 0 for st in t.stride()[:-1])
    )


def wuk_born_q_supported(q_nope: torch.Tensor, w_kc: torch.Tensor, q_rope: Optional[torch.Tensor]) -> bool:
    if TensorDescriptor is None or q_rope is None:
        return False
    if q_nope.dim() != 3 or w_kc.dim() != 3 or q_rope.dim() != 3:
        return False
    t, h, k = q_nope.shape
    hw, kw, n = w_kc.shape
    return (
        q_nope.dtype == w_kc.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.is_cuda
        and hw == h
        and kw == k
        and k % 64 == 0
        and n % 256 == 0
        and tuple(q_rope.shape[:2]) == (t, h)
        and q_rope.shape[-1] in (16, 32, 64, 128)
        and q_rope.stride(-1) == 1
        and w_kc.transpose(1, 2).is_contiguous()
        and _tma_ok(q_nope)
    )


def wuv_supported(attn: torch.Tensor, w_vc: torch.Tensor) -> bool:
    if TensorDescriptor is None or attn.dim() != 3 or w_vc.dim() != 3:
        return False
    t, h, k = attn.shape
    hw, kw, n = w_vc.shape
    return (
        attn.dtype == w_vc.dtype == torch.bfloat16
        and attn.is_cuda
        and hw == h
        and kw == k
        and k % 128 == 0
        and n % 256 == 0
        and w_vc.transpose(1, 2).is_contiguous()
        and _tma_ok(attn)
    )


@triton.jit
def _wuk_born_q_kernel(
    q_out,  # [T, H, N + R] e4m3
    a_ptr,  # q_nope [T, H, K] bf16 (any token / head stride, unit last stride)
    b_ptr,  # w_kc [H, K, N] bf16 (any strides)
    r_ptr,  # q_rope [T, H, R] bf16 (post-rope)
    T,
    qo_s0,
    qo_s1,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    b_s2,
    r_s0,
    r_s1,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
):
    NB: tl.constexpr = N // BN
    pid = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    pid_m = pid // NB
    pid_n = pid % NB
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_mask = offs_m < T
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_rows = a_ptr + offs_m[:, None] * a_s0 + h * a_s1
    b_head = b_ptr + h * b_s0
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        a = tl.load(a_rows + (k0 + offs_k)[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(b_head + (k0 + offs_k)[:, None] * b_s1 + offs_n[None, :] * b_s2)
        acc = tl.dot(a, b, acc)
    val = acc.to(tl.bfloat16).to(tl.float32)
    q_rows = q_out + offs_m[:, None] * qo_s0 + h * qo_s1
    tl.store(q_rows + offs_n[None, :], val.to(q_out.dtype.element_ty), mask=m_mask[:, None])
    if pid_n == 0:
        offs_r = tl.arange(0, R)
        r = tl.load(r_ptr + offs_m[:, None] * r_s0 + h * r_s1 + offs_r[None, :], mask=m_mask[:, None], other=0.0)
        tl.store(q_rows + N + offs_r[None, :], r.to(tl.float32).to(q_out.dtype.element_ty), mask=m_mask[:, None])


def wuk_born_q_fp8(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_rope: torch.Tensor,
    out: torch.Tensor = None,
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    stages: int = 3,
    num_warps: int = 8,
) -> torch.Tensor:
    """fp8 MLA query ``[T, H, N + R]`` straight from the pre-absorb q_nope (see module doc)."""
    t, h, k = q_nope.shape
    hw, kw, n = w_kc.shape
    r = q_rope.shape[-1]
    assert hw == h and kw == k and q_rope.shape[:2] == (t, h)
    assert q_nope.dtype == w_kc.dtype == q_rope.dtype == torch.bfloat16
    assert q_nope.stride(-1) == 1 and q_rope.stride(-1) == 1
    assert k % bk == 0 and n % bn == 0
    if out is None:
        out = torch.empty((t, h, n + r), dtype=torch.float8_e4m3fn, device=q_nope.device)
    assert out.shape == (t, h, n + r) and out.stride(-1) == 1 and out.dtype == torch.float8_e4m3fn
    if t == 0:
        return out
    grid = (triton.cdiv(t, bm) * (n // bn), h)
    _wuk_born_q_kernel[grid](
        out,
        q_nope,
        w_kc,
        q_rope,
        t,
        out.stride(0),
        out.stride(1),
        q_nope.stride(0),
        q_nope.stride(1),
        w_kc.stride(0),
        w_kc.stride(1),
        w_kc.stride(2),
        q_rope.stride(0),
        q_rope.stride(1),
        K=k,
        N=n,
        R=r,
        BM=bm,
        BN=bn,
        BK=bk,
        STAGES=stages,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _ue8m0(amax, INV448: tl.constexpr):
    # compute_ue8m0_sf of mxfp8_quantize_swizzled.cuh, on fp32 amax.
    normalized = amax * INV448
    bits = normalized.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    bump = ((mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))).to(tl.uint32)
    sf = tl.minimum(exponent + bump, tl.full(exponent.shape, 254, tl.uint32))
    sf = tl.where(normalized <= 0.0, tl.zeros_like(sf), sf)
    sf = tl.where((exponent == 0xFF) & (mantissa != 0), tl.full(sf.shape, 255, tl.uint32), sf)
    return sf


@triton.jit
def _wuv_mxfp8_kernel(
    out_ptr,  # [T, H * N] e4m3
    sf_ptr,  # uint32 words of the 128x4 swizzled scales, padded_T * (H * N / 32) bytes
    a_ptr,  # attn [T, H, K] bf16
    b_ptr,  # w_vc [H, K, N] bf16
    T,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    b_s2,
    H,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    INV448: tl.constexpr,
):
    NB: tl.constexpr = N // BN
    G: tl.constexpr = BN // 32  # 32-column scale groups per tile
    pid = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    pid_m = pid // NB
    pid_n = pid % NB
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_mask = offs_m < T
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_rows = a_ptr + offs_m[:, None] * a_s0 + h * a_s1
    b_head = b_ptr + h * b_s0
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        a = tl.load(a_rows + (k0 + offs_k)[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(b_head + (k0 + offs_k)[:, None] * b_s1 + offs_n[None, :] * b_s2)
        acc = tl.dot(a, b, acc)
    v = acc.to(tl.bfloat16).to(tl.float32)
    v3 = tl.reshape(v, (BM, G, 32))
    amax = tl.max(tl.abs(v3), axis=2)  # [BM, G]
    sf = _ue8m0(amax, INV448)
    qs = tl.where((sf == 0) | (sf >= 255), 0.0, ((254 - sf) << 23).to(tl.float32, bitcast=True))
    q = tl.reshape(v3 * qs[:, :, None], (BM, BN)).to(out_ptr.dtype.element_ty)
    ncols = H * N
    col0 = h * N + pid_n * BN
    tl.store(out_ptr + offs_m[:, None] * ncols + col0 + tl.arange(0, BN)[None, :], q, mask=m_mask[:, None])
    # Scales: rows past T get 0 (the stock kernel zeroes the padded scale rows).
    sf = tl.where(m_mask[:, None], sf, tl.zeros_like(sf))
    sf4 = tl.reshape(sf, (BM, G // 4, 4))
    sh = tl.arange(0, 4).to(tl.uint32) * 8
    word = tl.sum(sf4 << sh[None, None, :], axis=2)  # [BM, G // 4] packed little-endian bytes
    col_blocks = ncols // 128
    cb = col0 // 128 + tl.arange(0, G // 4)  # 128-column blocks of this tile
    r = offs_m
    tile = (r[:, None] >> 7) * col_blocks + cb[None, :]
    woff = (tile << 7) + ((r[:, None] & 31) << 2) + ((r[:, None] & 127) >> 5)
    tl.store(sf_ptr + woff, word.to(tl.int32, bitcast=True))


def wuv_bmm_mxfp8(
    attn: torch.Tensor,
    w_vc: torch.Tensor,
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    stages: int = 3,
    num_warps: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``mxfp8_quantize_swizzled(bmm(attn.transpose(0, 1), w_vc).transpose(0, 1).flatten(1))`` in one kernel."""
    t, h, k = attn.shape
    hw, kw, n = w_vc.shape
    assert hw == h and kw == k
    assert attn.dtype == w_vc.dtype == torch.bfloat16 and attn.stride(-1) == 1
    assert k % bk == 0 and n % bn == 0 and bn % 128 == 0 and bm % 128 == 0
    ncols = h * n
    assert ncols % 128 == 0
    padded = ((t + 127) // 128) * 128
    out = torch.empty((t, ncols), dtype=torch.float8_e4m3fn, device=attn.device)
    scales = torch.empty((padded * (ncols // 32),), dtype=torch.uint8, device=attn.device)
    if t == 0:
        return out, scales
    grid = (triton.cdiv(t, bm) * (n // bn), h)
    _wuv_mxfp8_kernel[grid](
        out,
        scales.view(torch.int32),
        attn,
        w_vc,
        t,
        attn.stride(0),
        attn.stride(1),
        w_vc.stride(0),
        w_vc.stride(1),
        w_vc.stride(2),
        h,
        K=k,
        N=n,
        BM=bm,
        BN=bn,
        BK=bk,
        STAGES=stages,
        INV448=_INV448_F32,
        num_warps=num_warps,
    )
    return out, scales


# ---------------------------------------------------------------------------------------------------------------
# v2: persistent TMA kernels (host-side tensor descriptors, so CUDA-graph capture bakes them by value).
# ---------------------------------------------------------------------------------------------------------------

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:  # noqa: BLE001
    TensorDescriptor = None

_NUM_SMS = {}


def _num_sms(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


@triton.jit
def _wuk_tma_kernel(
    a_desc,  # q_nope [T, H, K] block [BM, 1, BK]
    b_desc,  # w_kc^T [H * N, K] block [BN, BK]
    o_desc,  # q_out [T, H, N + R] block [BM, 1, BN] (or BN // 2 with SUBTILE)
    r_desc,  # q_rope [T, H, R] block [BM, 1, R] (ROPE_MODE 3)
    or_desc,  # q_out [T, H, N + R] block [BM, 1, R] (ROPE_MODE 3)
    q_out,
    r_ptr,
    T,
    H,
    qo_s0,
    qo_s1,
    r_s0,
    r_s1,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    WS: tl.constexpr,
    SUBTILE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    ROPE_MODE: tl.constexpr,  # 0 none (timing only), 1 tail loop, 2 in-tile pointer copy, 3 in-tile TMA copy
):
    start = tl.program_id(0)
    NB: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    num_m = tl.cdiv(T, BM)
    per_head = num_m * NB
    tiles = H * per_head
    odt = q_out.dtype.element_ty
    for tile in tl.range(start, tiles, NUM_PROGS, flatten=True, warp_specialize=WS):
        h = tile // per_head
        rem = tile % per_head
        pid_m = rem // NB
        pid_n = rem % NB
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(KT):
            a = a_desc.load([pid_m * BM, h, ki * BK]).reshape(BM, BK)
            b = b_desc.load([h * N + pid_n * BN, ki * BK])
            acc = tl.dot(a, b.T, acc)
        if SUBTILE:
            acc3 = tl.permute(tl.reshape(acc, (BM, 2, BN // 2)), (0, 2, 1))
            c0, c1 = tl.split(acc3)
            o_desc.store([pid_m * BM, h, pid_n * BN], c0.to(tl.bfloat16).to(tl.float32).to(odt).reshape(BM, 1, BN // 2))
            o_desc.store([pid_m * BM, h, pid_n * BN + BN // 2],
                         c1.to(tl.bfloat16).to(tl.float32).to(odt).reshape(BM, 1, BN // 2))
        else:
            o_desc.store([pid_m * BM, h, pid_n * BN], acc.to(tl.bfloat16).to(tl.float32).to(odt).reshape(BM, 1, BN))
        if ROPE_MODE == 2:
            if pid_n == NB - 1:
                offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
                mm = offs_m < T
                offs_rr = tl.arange(0, R)
                xr = tl.load(r_ptr + (offs_m * r_s0 + h * r_s1)[:, None] + offs_rr[None, :], mask=mm[:, None],
                             other=0.0)
                tl.store(q_out + (offs_m * qo_s0 + h * qo_s1 + N)[:, None] + offs_rr[None, :],
                         xr.to(tl.float32).to(odt), mask=mm[:, None])
        if ROPE_MODE == 3:
            if pid_n == NB - 1:
                xr = r_desc.load([pid_m * BM, h, 0])
                or_desc.store([pid_m * BM, h, N], xr.to(tl.float32).to(odt))
    # rope half: rows (t, h) in chunks of ROPE_ROWS
    offs_r = tl.arange(0, R)
    n_rows = T * H if ROPE_MODE == 1 else 0
    for c in range(start, tl.cdiv(n_rows, ROPE_ROWS), NUM_PROGS):
        rows = (c * ROPE_ROWS + tl.arange(0, ROPE_ROWS)).to(tl.int64)
        live = rows < n_rows
        t = rows // H
        hh = rows % H
        x = tl.load(r_ptr + (t * r_s0 + hh * r_s1)[:, None] + offs_r[None, :], mask=live[:, None], other=0.0)
        tl.store(q_out + (t * qo_s0 + hh * qo_s1 + N)[:, None] + offs_r[None, :], x.to(tl.float32).to(odt),
                 mask=live[:, None])


def wuk_born_q_fp8_tma(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_rope: torch.Tensor,
    out: torch.Tensor = None,
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    num_warps: int = 8,
    num_stages: int = 3,
    ws: bool = True,
    subtile: bool = True,
    persistent: bool = True,
    rope_mode: int = 3,
) -> torch.Tensor:
    t, h, k = q_nope.shape
    n = w_kc.shape[-1]
    r = q_rope.shape[-1]
    if out is None:
        out = torch.empty((t, h, n + r), dtype=torch.float8_e4m3fn, device=q_nope.device)
    if t == 0:
        return out
    wt = w_kc.transpose(1, 2)  # [H, N, K]
    assert wt.is_contiguous() and q_nope.stride(-1) == 1 and out.stride(-1) == 1
    a_desc = TensorDescriptor(q_nope, [t, h, k], [q_nope.stride(0), q_nope.stride(1), 1], [bm, 1, bk])
    b_desc = TensorDescriptor(wt, [h * n, k], [k, 1], [bn, bk])
    obn = bn // 2 if subtile else bn
    o_desc = TensorDescriptor(out, [t, h, n + r], [out.stride(0), out.stride(1), 1], [bm, 1, obn])
    if rope_mode == 3 and not _tma_ok(q_rope):
        rope_mode = 2
    if rope_mode == 3:
        r_desc = TensorDescriptor(q_rope, [t, h, r], [q_rope.stride(0), q_rope.stride(1), 1], [bm, 1, r])
        or_desc = TensorDescriptor(out, [t, h, n + r], [out.stride(0), out.stride(1), 1], [bm, 1, r])
    else:
        r_desc = or_desc = o_desc
    tiles = h * triton.cdiv(t, bm) * (n // bn)
    progs = _progs(tiles, q_nope.device) if persistent else tiles
    _wuk_tma_kernel[(progs,)](
        a_desc, b_desc, o_desc, r_desc, or_desc, out, q_rope, t, h,
        out.stride(0), out.stride(1), q_rope.stride(0), q_rope.stride(1),
        K=k, N=n, R=r, BM=bm, BN=bn, BK=bk, NUM_PROGS=progs, WS=ws, SUBTILE=subtile, ROPE_ROWS=64,
        ROPE_MODE=rope_mode,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


@triton.jit
def _quant_store(v, o_desc, sf_ptr, row0, col0, m_mask, offs_m, col_blocks, BM: tl.constexpr, W: tl.constexpr,
                 INV448: tl.constexpr):
    # v: [BM, W] fp32 of bf16-rounded values, W a multiple of 128; stores e4m3 data + packed UE8M0 scale words.
    G: tl.constexpr = W // 32
    v3 = tl.reshape(v, (BM, G, 32))
    amax = tl.max(tl.abs(v3), axis=2)
    sf = _ue8m0(amax, INV448)
    qs = tl.where((sf == 0) | (sf >= 255), 0.0, ((254 - sf) << 23).to(tl.float32, bitcast=True))
    q = tl.reshape(v3 * qs[:, :, None], (BM, W)).to(tl.float8e4nv)
    o_desc.store([row0, col0], q)
    sf = tl.where(m_mask[:, None], sf, tl.zeros_like(sf))
    sf4 = tl.reshape(sf, (BM, G // 4, 4))
    sh = tl.arange(0, 4).to(tl.uint32) * 8
    word = tl.sum(sf4 << sh[None, None, :], axis=2)
    cb = col0 // 128 + tl.arange(0, G // 4)
    tile = (offs_m[:, None] >> 7) * col_blocks + cb[None, :]
    woff = (tile << 7) + ((offs_m[:, None] & 31) << 2) + ((offs_m[:, None] & 127) >> 5)
    tl.store(sf_ptr + woff, word.to(tl.int32, bitcast=True))


@triton.jit
def _wuv_tma_kernel(
    a_desc,  # attn [T, H, K] block [BM, 1, BK]
    b_desc,  # w_vc^T [H * N, K] block [BN, BK]
    o_desc,  # out [T, H * N] e4m3 block [BM, BN] (BN // 2 with SUBTILE)
    sf_ptr,
    T,
    H,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    WS: tl.constexpr,
    SUBTILE: tl.constexpr,
    INV448: tl.constexpr,
):
    start = tl.program_id(0)
    NB: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    num_m = tl.cdiv(T, BM)
    per_head = num_m * NB
    tiles = H * per_head
    col_blocks = (H * N) // 128
    for tile in tl.range(start, tiles, NUM_PROGS, flatten=True, warp_specialize=WS):
        h = tile // per_head
        rem = tile % per_head
        pid_m = rem // NB
        pid_n = rem % NB
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(KT):
            a = a_desc.load([pid_m * BM, h, ki * BK]).reshape(BM, BK)
            b = b_desc.load([h * N + pid_n * BN, ki * BK])
            acc = tl.dot(a, b.T, acc)
        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        m_mask = offs_m < T
        col0 = h * N + pid_n * BN
        if SUBTILE:
            acc3 = tl.permute(tl.reshape(acc, (BM, 2, BN // 2)), (0, 2, 1))
            c0, c1 = tl.split(acc3)
            _quant_store(c0.to(tl.bfloat16).to(tl.float32), o_desc, sf_ptr, pid_m * BM, col0, m_mask, offs_m,
                         col_blocks, BM, BN // 2, INV448)
            _quant_store(c1.to(tl.bfloat16).to(tl.float32), o_desc, sf_ptr, pid_m * BM, col0 + BN // 2, m_mask,
                         offs_m, col_blocks, BM, BN // 2, INV448)
        else:
            _quant_store(acc.to(tl.bfloat16).to(tl.float32), o_desc, sf_ptr, pid_m * BM, col0, m_mask, offs_m,
                         col_blocks, BM, BN, INV448)


def wuv_bmm_mxfp8_tma(
    attn: torch.Tensor,
    w_vc: torch.Tensor,
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    num_warps: int = 8,
    num_stages: int = 4,
    ws: bool = True,
    subtile: bool = True,
    persistent: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t, h, k = attn.shape
    n = w_vc.shape[-1]
    ncols = h * n
    padded = ((t + 127) // 128) * 128
    out = torch.empty((t, ncols), dtype=torch.float8_e4m3fn, device=attn.device)
    scales = torch.empty((padded * (ncols // 32),), dtype=torch.uint8, device=attn.device)
    if t == 0:
        return out, scales
    wt = w_vc.transpose(1, 2)  # [H, N, K]
    assert wt.is_contiguous() and attn.stride(-1) == 1
    a_desc = TensorDescriptor(attn, [t, h, k], [attn.stride(0), attn.stride(1), 1], [bm, 1, bk])
    b_desc = TensorDescriptor(wt, [h * n, k], [k, 1], [bn, bk])
    obn = bn // 2 if subtile else bn
    o_desc = TensorDescriptor(out, [t, ncols], [ncols, 1], [bm, obn])
    tiles = h * triton.cdiv(t, bm) * (n // bn)
    progs = _progs(tiles, attn.device) if persistent else tiles
    _wuv_tma_kernel[(progs,)](
        a_desc, b_desc, o_desc, scales.view(torch.int32), t, h,
        K=k, N=n, BM=bm, BN=bn, BK=bk, NUM_PROGS=progs, WS=ws, SUBTILE=subtile, INV448=_INV448_F32,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out, scales


# ---------------------------------------------------------------------------------------------------------------
# R1 v3 (value bit 3, with bit 0): the W_UK GEMM as a CuTe DSL persistent tcgen05 GEMM (SGLang's vendored CUTLASS
# PersistentDenseGemmKernel, ungated, 2-CTA MMA 256x256, cluster 2x1, acc_op fp32 -> bf16 -> fp32 before the e4m3
# cast) over the 64 heads as the L mode, plus a TMA rope-half cast kernel. GB300 T=4096: CuTe GEMM 45.0 us vs the
# Triton v2 GEMM 60.9 us; bitwise vs stock at T 7..4096, eager and graph (pfk-5 mbc1 / mbc2).

@triton.jit
def _rope_cast_kernel(r_desc, o_desc, T, BM: tl.constexpr, HB: tl.constexpr, N: tl.constexpr,
                      TRIGGER: tl.constexpr):
    if TRIGGER:  # let the PDL-launched GEMM's CTAs start as SMs free up (it still waits for our completion)
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    nm = tl.cdiv(T, BM)
    hb = pid // nm
    m = pid - hb * nm
    x = r_desc.load([m * BM, hb * HB, 0])
    o_desc.store([m * BM, hb * HB, N], x.to(tl.float32).to(o_desc.dtype))


ROPE_CAST_CFG = (128, 1, 4)  # BM rows, HB heads per box, warps
ROPE_PDL_TRIGGER = True  # mbc3: -1 us at T=4096 (GEMM CTAs launch early, still wait for completion)


def rope_cast_fp8(q_rope: torch.Tensor, out: torch.Tensor, cfg=None) -> torch.Tensor:
    """out[t, h, N:] = e4m3(q_rope[t, h, :]) (fp32 -> e4m3 RNE satfinite, as mla_cast_fp8)."""
    bm, hb, nw = cfg or ROPE_CAST_CFG
    t, h, r = q_rope.shape
    n = out.shape[-1] - r
    if t == 0:
        return out
    hb = hb if h % hb == 0 else 1
    r_desc = TensorDescriptor(q_rope, [t, h, r], [q_rope.stride(0), q_rope.stride(1), 1], [bm, hb, r])
    o_desc = TensorDescriptor(out, [t, h, n + r], [out.stride(0), out.stride(1), 1], [bm, hb, r])
    _rope_cast_kernel[(triton.cdiv(t, bm) * (h // hb),)](r_desc, o_desc, t, BM=bm, HB=hb, N=n,
                                                         TRIGGER=ROPE_PDL_TRIGGER, num_warps=nw)
    return out


_CUTE_WUK = {}
CUTE_WUK_CFG = (True, (256, 256), (2, 1))  # use_2cta, mma tiler (M, N), cluster (M, N)
CUTE_WUK_PDL = True  # the GEMM launches with PDL after the rope-cast kernel (prologue overlap only)


def _cute_tensor(x: torch.Tensor, fp8: bool = False):
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    if fp8:
        t = from_dlpack(x.view(torch.uint8), assumed_align=16)
        t.element_type = cutlass.Float8E4M3FN
    else:
        t = from_dlpack(x, assumed_align=16)
    return t.mark_layout_dynamic(leading_dim=1 if x.dim() == 3 else 0)


def cute_wuk_available() -> bool:
    if "ok" not in _CUTE_WUK:
        try:
            import cutlass  # noqa: F401
            import cutlass.cute  # noqa: F401

            from sglang.kernels.ops.communication import cutlass_all_gather_gemm  # noqa: F401

            _CUTE_WUK["ok"] = torch.cuda.get_device_capability()[0] == 10
        except Exception:  # noqa: BLE001
            _CUTE_WUK["ok"] = False
    return _CUTE_WUK["ok"]


def _cute_wuk_fn(a, b, c, pdl=None):
    """Compile once per device (dynamic layouts: any T, the heads are the L mode)."""
    pdl = CUTE_WUK_PDL if pdl is None else pdl
    dev = (a.device.index, CUTE_WUK_CFG, pdl)
    if dev in _CUTE_WUK:
        return _CUTE_WUK[dev]
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.communication.cutlass_all_gather_gemm import PersistentDenseGemmKernel

    two, tile, cluster = CUTE_WUK_CFG
    gemm = PersistentDenseGemmKernel(cutlass.Float32, two, tile, cluster, True, gated_a_load=False,
                                     acc_op=lambda x: x.to(cutlass.BFloat16).to(cutlass.Float32),
                                     pdl=pdl)
    flags = torch.ones(8, dtype=torch.int32, device=a.device)
    fl = _cute_tensor(flags)
    cs = cluster[0] * cluster[1]
    try:
        maxc = cutlass.utils.HardwareInfo().get_max_active_clusters(cs)
    except Exception:  # noqa: BLE001
        maxc = _num_sms(a.device) // cs
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = cute.compile(gemm, _cute_tensor(a), _cute_tensor(b), _cute_tensor(c, True), maxc, stream,
                      rows_per_rank=cutlass.Int32(1), gate_a_flags=fl)
    _CUTE_WUK[dev] = (fn, fl, flags, cuda, cutlass)
    return _CUTE_WUK[dev]


def wuk_born_q_fp8_cute(q_nope: torch.Tensor, w_kc: torch.Tensor, q_rope: torch.Tensor,
                        out: torch.Tensor = None, rope_done: bool = False) -> torch.Tensor:
    """Same contract and bytes as wuk_born_q_fp8_tma: [T, H, N + R] e4m3 (rope half first, then the CuTe GEMM).
    rope_done: out[:, :, N:] already holds the e4m3 rope half (the mrope kernel wrote it, see
    MRotaryEmbedding.forward_single_triton_into_fp8); only the GEMM runs, launched without PDL."""
    t, h, k = q_nope.shape
    n = w_kc.shape[-1]
    r = q_rope.shape[-1]
    if out is None:
        out = torch.empty((t, h, n + r), dtype=torch.float8_e4m3fn, device=q_nope.device)
    if t == 0:
        return out
    if not rope_done:
        rope_cast_fp8(q_rope, out)
    a = q_nope.permute(0, 2, 1)  # (T, K, H)
    b = w_kc.transpose(1, 2).permute(1, 2, 0)  # (N, K, H), K-major
    c = out[:, :, :n].permute(0, 2, 1)  # (T, N, H)
    fn, fl, _, cuda, cutlass = _cute_wuk_fn(a, b, c, pdl=False if rope_done else None)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(_cute_tensor(a), _cute_tensor(b), _cute_tensor(c, True), stream, rows_per_rank=cutlass.Int32(1),
       gate_a_flags=fl)
    return out


def merged_q_buffer(q_nope: torch.Tensor, w_kc: torch.Tensor, rope_dim: int) -> torch.Tensor:
    t, h, _ = q_nope.shape
    return torch.empty((t, h, w_kc.shape[-1] + rope_dim), dtype=torch.float8_e4m3fn, device=q_nope.device)


def wuk_cute_supported(q_nope: torch.Tensor, w_kc: torch.Tensor, q_rope: Optional[torch.Tensor]) -> bool:
    return (
        wuk_born_q_supported(q_nope, w_kc, q_rope)
        and _tma_ok(q_rope)
        and q_nope.shape[-1] % 64 == 0
        and w_kc.shape[-1] % 256 == 0
        and cute_wuk_available()
    )
