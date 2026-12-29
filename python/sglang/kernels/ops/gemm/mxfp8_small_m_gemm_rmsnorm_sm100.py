"""q_b with the q_a RMSNorm + MXFP8 1x32 quant folded into its prologue (SM100 / SM103, K = 2048, 1..16 rows).

out = mxfp8_small_m_gemm(quant(rmsnorm(x, gamma, eps)), w): the activation operand is bit-identical to
fused_dual_rmsnorm_mxfp8_g32's q output, so the result equals that norm followed by mxfp8_small_m_gemm_sm100 with the
same (tok, stages, split_k) bit for bit. Removes the norm launch between q_a and q_b on decode rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import is_supported_arch

if TYPE_CHECKING:
    from tvm_ffi.module import Module

K_DIM = 2048

# (tok, stages, split_k) by (rows <= 8 / <= 16, n): every K tile of a CTA in its own stage, split_k 1/2/4.
_CONFIGS_LE8: dict[int, tuple[int, int, int]] = {1024: (8, 4, 4), 2048: (8, 4, 4)}
# n 2048 at rows <= 16: (16, 4, 4) 11.65 us vs (16, 8, 2) 11.90 us (front chain, ND7).
_CONFIGS_LE16: dict[int, tuple[int, int, int]] = {1024: (16, 4, 4), 2048: (16, 4, 4)}


def select_config(m: int, n: int) -> Optional[Tuple[int, int, int]]:
    if m <= 0:
        return None
    if m <= 8:
        return _CONFIGS_LE8.get(n)
    if m <= 16:
        return _CONFIGS_LE16.get(n)
    return None


def can_use(x: torch.Tensor, gamma: torch.Tensor, w: torch.Tensor) -> Optional[Tuple[int, int, int]]:
    if not (
        is_supported_arch()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == K_DIM
        and x.stride(1) == 1
        and (x.stride(0) * 2) % 16 == 0
        and x.data_ptr() % 16 == 0
        and gamma.dtype == torch.bfloat16
        and gamma.is_contiguous()
        and gamma.numel() == K_DIM
        and w.dtype == torch.float8_e4m3fn
        and w.ndim == 2
        and w.shape[1] == K_DIM
        and w.is_contiguous()
    ):
        return None
    return select_config(x.shape[0], w.shape[0])


@cache_once
def _jit_module(tok: int, stages: int, split_k: int) -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_small_m_gemm_rmsnorm_sm100 requires SM100 or SM103")
    args = make_cpp_args(tok, stages, split_k, is_arch_support_pdl())
    return load_jit(
        "mxfp8_small_m_gemm_rmsnorm_sm100",
        *args,
        cuda_files=["gemm/mxfp8_small_m_gemm_rmsnorm_sm100.cuh"],
        cuda_wrappers=[("run", f"mxfp8_small_m_gemm_rmsnorm<{args}>")],
    )


def mxfp8_small_m_gemm_rmsnorm_sm100(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    config: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """x: [M, 2048] bf16 pre-norm (row stride free); gamma: [2048] bf16; w: [N, 2048] e4m3; w_scale: 128x4-swizzled
    UE8M0 (block_scale_interleave). Returns bf16 [M, N]."""
    m = x.shape[0]
    n = w.shape[0]
    cfg = config if config is not None else select_config(m, n)
    if cfg is None:
        raise ValueError(f"unsupported shape M={m} N={n}")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_module(*cfg).run(out, x, gamma, w, w_scale.view(torch.uint8).reshape(-1), float(eps))
    return out
