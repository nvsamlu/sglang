"""Few-row BF16 batched GEMM with PDL support for MLA W_UK / W_UV projections (SM90+).

Computes ``out[m, h, n] = sum_k x[m, h, k] * w[h, k, n]`` where ``w.transpose(1, 2)``
is contiguous ``[H, N, K]`` (MLA's ``w_kc`` and ``w_vc`` layout).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 16
MAX_MXFP8_ROWS = 8
# dep-1 (campaign): W_UV + fused MXFP8 quant for 9..32 rows (DEP decode at attention-TP1 runs 12-36 rows per rank).
# Off unless SGLANG_BMM_MXFP8_MT_MAX_ROWS is set (16, 24 or 32); the <= 8-row path is unchanged.
import os as _os

_MXFP8_MT_MAX_ROWS = min(32, int(_os.environ.get("SGLANG_BMM_MXFP8_MT_MAX_ROWS", "0") or 0))
# CTAs/SM register cap for the 25-32-row variant (1 = compiler's choice); measured in dep/bench/ubench_wuv.py.
_MXFP8_MT_MINB32 = int(_os.environ.get("SGLANG_BMM_MXFP8_MT_MINB32", "1") or 1)
_TILE_N = 16
_CHUNK_K = 32

# (num_warps, chunks_per_warp, tiles_per_cta) keyed by (H, N, K), tuned on SM103.
_SHAPE_CONFIGS = {
    (8, 512, 192): (6, 1, 1),  # W_UK: 8 * (512 / 16) = 256 CTAs
    (8, 256, 512): (8, 2, 1),  # W_UV: 8 * (256 / 16) = 128 CTAs
    (16, 512, 192): (6, 1, 4),  # H=16 W_UK: 128 CTAs
    (16, 256, 512): (8, 2, 2),  # H=16 W_UV: 128 CTAs
}
# H=4 (GLM LoopLM TP16, 64 heads): the H=8 configs (tp16-1, untuned).
_H4_SHAPE_CONFIGS = {
    (4, 512, 192): (6, 1, 1),  # W_UK: 4 * (512 / 16) = 128 CTAs
    (4, 256, 512): (8, 2, 1),  # W_UV: 4 * (256 / 16) = 64 CTAs
}


def _h4_coverage() -> bool:
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_GLM_LOOP_H4_COVERAGE.get())


# H=64 W_UK (attention-TP1 / DEP decode), 1..SGLANG_BMM_SMALL_M_H64_MAX_ROWS (default 48, at most 64) rows, on its
# own kernel (Bf16BmmH64: one warp per 16 columns over the whole K, weights requested before the PDL wait). Opt-in:
# SGLANG_BMM_SMALL_M_H64=<warps per CTA, 4 or 8> ("1": 8); unset / "0": torch.bmm as before.
_H64_SHAPE = (64, 512, 192)
_H64_MAX_ROWS = 64


def h64_warps(m: int, h: int, n: int, k: int) -> int:
    """Warps per CTA of the H=64 W_UK kernel for this shape, 0 when it does not apply."""
    if (h, n, k) != _H64_SHAPE:
        return 0
    spec = os.environ.get("SGLANG_BMM_SMALL_M_H64", "0").strip().lower()
    if spec in ("", "0", "off"):
        return 0
    warps = 8 if spec in ("1", "on") else int(spec)
    max_rows = min(
        int(os.environ.get("SGLANG_BMM_SMALL_M_H64_MAX_ROWS", "48")), _H64_MAX_ROWS
    )
    return warps if warps in (4, 8) and 1 <= m <= max_rows else 0


def bmm_small_m_config(
    m: int, h: int, n: int, k: int
) -> Optional[Tuple[int, int, int]]:
    if not 1 <= m <= MAX_ROWS or k % _CHUNK_K or n % _TILE_N:
        return None
    if h == 4 and _h4_coverage():
        return _H4_SHAPE_CONFIGS.get((h, n, k))
    return _SHAPE_CONFIGS.get((h, n, k))


@cache_once
def _jit_bmm_h64_module(m: int, warps: int, fused: bool) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_h64 requires SM90+")
    args = make_cpp_args(m, warps, is_arch_support_pdl())
    name = "Bf16BmmH64ConcatQFp8" if fused else "Bf16BmmH64"
    return load_jit(
        "bf16_bmm_h64_concat_q_fp8" if fused else "bf16_bmm_h64",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"{name}<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_bmm_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    tiles_per_cta: int,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, tiles_per_cta, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallM<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_bf16_bmm_small_m(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``x[M, H, K]`` and ``w[H, K, N]`` qualify for ``bf16_bmm_small_m``."""
    if (
        not x.is_cuda
        or not w.is_cuda
        or x.device != w.device
        or not is_cuda_sm_at_least(9, x.device)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 3
        or w.ndim != 3
    ):
        return False
    m, h, k = x.shape
    if w.shape[0] != h or w.shape[1] != k:
        return False
    n = w.shape[2]
    if bmm_small_m_config(m, h, n, k) is None and not h64_warps(m, h, n, k):
        return False
    if x.stride(2) != 1 or (x.stride(0) * 2) % 16 != 0 or (x.stride(1) * 2) % 16 != 0:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    # w.transpose(1, 2) must be contiguous along K with 16-byte aligned head stride (w_s0, K, 1)
    return w.stride(1) == 1 and w.stride(2) == k and (w.stride(0) * 2) % 16 == 0


def bf16_bmm_small_m(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    config: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Compute ``out[M, H, N] = einsum('mhk,hkn->mhn', x, w)`` using SM90+ PDL BF16 MMA."""
    m, h, k = x.shape
    n = w.shape[2]
    warps = h64_warps(m, h, n, k) if config is None else 0
    cfg = bmm_small_m_config(m, h, n, k) if config is None else config
    if cfg is None and not warps:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m shape: M={m}, H={h}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, h, n), dtype=torch.bfloat16, device=x.device)
    w_t = w.transpose(1, 2)
    if cfg is None:
        _jit_bmm_h64_module(m, warps, False).run(x, w_t, out)
    else:
        _jit_bmm_module(m, k, *cfg).run(x, w_t, out)
    return out


def can_use_bf16_bmm_small_m_concat_q_fp8(
    x: torch.Tensor, w: torch.Tensor, q_out: torch.Tensor
) -> bool:
    """Whether ``bf16_bmm_small_m_concat_q_fp8`` covers W_UK ``x[M, 64, 192] @ w[64, 192, 512]`` into the e4m3
    query ``q_out[M, 64, 576]`` (SGLANG_BMM_SMALL_M_H64 on)."""
    if not can_use_bf16_bmm_small_m(x, w):
        return False
    m, h, k = x.shape
    if not h64_warps(m, h, w.shape[2], k):
        return False
    return (
        q_out.dtype in (torch.float8_e4m3fn, torch.uint8)
        and tuple(q_out.shape) == (m, h, 576)
        and q_out.stride(2) == 1
        and q_out.stride(0) % 16 == 0
        and q_out.stride(1) % 16 == 0
        and q_out.data_ptr() % 16 == 0
    )


def bf16_bmm_small_m_concat_q_fp8(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    q_out: torch.Tensor,
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q_rope: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    skip_loc: int = -1,
) -> torch.Tensor:
    """W_UK + the fused 64-head decode prep in one launch: ``q_out[:, :, :512]`` = e4m3(bf16(x @ w)),
    ``q_out[:, :, 512:]`` = e4m3(MRoPE(q_rope)), and the latent KV rows e4m3([k_nope | MRoPE(k_rope)]) at ``loc``
    (rows at ``skip_loc`` skipped): byte for byte this module's H=64 W_UK + ``set_mla_kv_concat_q_fp8(mrope=)``."""
    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    m, h, k = x.shape
    warps = h64_warps(m, h, w.shape[2], k)
    if not warps:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m_concat_q_fp8 shape: M={m}, H={h}, K={k}"
        )
    rotary_emb._match_cos_sin_cache_dtype(q_rope)
    buf = kv_buffer.view(kv_buffer.shape[0], -1)
    _jit_bmm_h64_module(m, warps, True).run(
        x,
        w.transpose(1, 2),
        q_out if q_out.dtype == torch.uint8 else q_out.view(torch.uint8),
        buf if buf.dtype == torch.uint8 else buf.view(torch.uint8),
        loc,
        k_nope.reshape(k_nope.shape[0], -1),
        k_rope.reshape(k_rope.shape[0], -1),
        q_rope,
        rotary_emb.cos_sin_cache,
        positions,
        _mrope_axis_bits(rotary_emb),
        skip_loc,
    )
    return q_out


@cache_once
def _jit_bmm_with_decode_prep_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    tiles_per_cta: int,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m_with_decode_prep requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, tiles_per_cta, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m_with_decode_prep",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallMWithDecodePrep<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def bf16_bmm_small_m_with_decode_prep(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q_rope: torch.Tensor,
    q_out: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    skip_loc: int = -1,
    out: Optional[torch.Tensor] = None,
    config: Optional[Tuple[int, int, int]] = None,
    k_weight: Optional[torch.Tensor] = None,
    k_eps: float = 0.0,
) -> torch.Tensor:
    """Compute W_UK BF16 BMM and GLM LoopLM decode prep (MRoPE + FP8 KV store) in one launch.

    k_weight: k_nope is the raw kv_a and its RMSNorm (weight k_weight, eps k_eps) runs in the KV-row warps, bit for
    bit as fused_dual_rmsnorm_mxfp8_g32's k path (the q_b norm-fold path skips that kernel)."""
    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    m, h, k = x.shape
    n = w.shape[2]
    cfg = bmm_small_m_config(m, h, n, k) if config is None else config
    if cfg is None:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m shape: M={m}, H={h}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, h, n), dtype=torch.bfloat16, device=x.device)
    rotary_emb._match_cos_sin_cache_dtype(q_rope)
    buf = kv_buffer.view(kv_buffer.shape[0], -1)
    w_t = w.transpose(1, 2)
    _jit_bmm_with_decode_prep_module(m, k, *cfg).run(
        x,
        w_t,
        out,
        buf if buf.dtype == torch.uint8 else buf.view(torch.uint8),
        loc,
        k_nope.reshape(k_nope.shape[0], -1),
        k_rope.reshape(k_rope.shape[0], -1),
        q_rope,
        q_out,
        rotary_emb.cos_sin_cache,
        positions,
        _mrope_axis_bits(rotary_emb),
        skip_loc,
        k_weight,
        float(k_eps),
    )
    return out


_MXFP8_SHAPE_CONFIGS = {
    (8, 256, 512): (8, 2, True),
    (16, 256, 512): (8, 2, False),
    (32, 256, 512): (8, 2, False),
    (64, 256, 512): (8, 2, False),
}
_H4_MXFP8_SHAPE_CONFIGS = {(4, 256, 512): (8, 2, True)}  # tp16-1: as H=8, untuned


def _mxfp8_config(h: int, n: int, k: int):
    if h == 4 and _h4_coverage():
        return _H4_MXFP8_SHAPE_CONFIGS.get((h, n, k))
    return _MXFP8_SHAPE_CONFIGS.get((h, n, k))


@cache_once
def _jit_bmm_mxfp8_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    cluster2: bool = False,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m_mxfp8 requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, is_arch_support_pdl(), cluster2)
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m_mxfp8",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallMMxfp8<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_bmm_mxfp8_mt_module(
    m_pad: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    min_blocks: int = 1,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m_mxfp8 requires SM90+")
    params = (m_pad, k, num_warps, chunks_per_warp, is_arch_support_pdl(), min_blocks)
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m_mxfp8_mt",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallMMxfp8Mt<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _mxfp8_rows_ok(m: int, cfg) -> bool:
    if 1 <= m <= MAX_MXFP8_ROWS and cfg[0] >= m:
        return True
    # 9..32 rows: the multi-tile variant, non-cluster configs only
    return MAX_MXFP8_ROWS < m <= _MXFP8_MT_MAX_ROWS and not cfg[2]


def can_use_bf16_bmm_small_m_mxfp8(x: torch.Tensor, w: torch.Tensor) -> bool:
    if (
        not x.is_cuda
        or not w.is_cuda
        or x.device != w.device
        or not is_cuda_sm_at_least(9, x.device)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 3
        or w.ndim != 3
    ):
        return False
    m, h, k = x.shape
    if not 1 <= m <= max(MAX_MXFP8_ROWS, _MXFP8_MT_MAX_ROWS) or w.shape[0] != h or w.shape[1] != k:
        return False
    n = w.shape[2]
    cfg = _mxfp8_config(h, n, k)
    if cfg is None or not _mxfp8_rows_ok(m, cfg) or n % 32 != 0:
        return False
    if x.stride(2) != 1 or (x.stride(0) * 2) % 16 != 0 or (x.stride(1) * 2) % 16 != 0:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    return w.stride(1) == 1 and w.stride(2) == k and (w.stride(0) * 2) % 16 == 0


def bf16_bmm_small_m_mxfp8(
    x: torch.Tensor,
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h, k = x.shape
    n = w.shape[2]
    cfg = _mxfp8_config(h, n, k)
    if cfg is None:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m_mxfp8 shape: M={m}, H={h}, N={n}, K={k}"
        )
    total_cols = h * n
    n_col_blocks = ((total_cols // 32) + 3) // 4
    q_out = torch.empty((m, total_cols), dtype=torch.float8_e4m3fn, device=x.device)
    scales_out = torch.empty(128 * n_col_blocks * 4, dtype=torch.uint8, device=x.device)
    w_t = w.transpose(1, 2)
    if m > MAX_MXFP8_ROWS:
        m_pad = (m + 7) // 8 * 8
        minb = _MXFP8_MT_MINB32 if m_pad > 24 else 1
        _jit_bmm_mxfp8_mt_module(m_pad, k, cfg[0], cfg[1], minb).run(x, w_t, q_out, scales_out)
    else:
        _jit_bmm_mxfp8_module(m, k, *cfg).run(x, w_t, q_out, scales_out)
    return q_out, scales_out
