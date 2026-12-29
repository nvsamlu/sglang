from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# SM103a (tok, stages, split_k) tuned on HBM-cold PDL chains; gated to K=6144.
_SM100_SMALL_M_CONFIGS_LE8: dict[tuple[int, int], tuple[int, int, int]] = {
    (2624, 6144): (8, 8, 4),
    (3072, 6144): (8, 8, 4),
    (4096, 6144): (8, 6, 4),
}

_SM100_SMALL_M_CONFIGS_LE16: dict[tuple[int, int], tuple[int, int, int]] = {
    (2624, 6144): (16, 8, 4),
    (3072, 6144): (16, 7, 4),
    (4096, 6144): (16, 6, 4),
}


# SGLANG_MXFP8_SMALL_M_PUSH_REDUCE=auto: push from this ATTENTION tensor-parallel size up (in-server A/Bs, tpmk 12-29:
# TP16 K5 B1/B2 decode cycles won; TP8 K3 B1 did not clear >= 0 against routing-content noise). Keyed on the attention
# TP width, not the TP world size, so attention-DP layouts (DEP16 / DEP32: world 16 / 32, attention TP 1) are not
# pushed by an unset env on a topology nobody measured; their recipes set the env explicitly.
_PUSH_REDUCE_AUTO_MIN_TP = 16


def default_push_reduce() -> bool:
    """SGLANG_MXFP8_SMALL_M_PUSH_REDUCE: the split-K st.async push reduce of the small-M kernels (mxfp8_small_m_gemm,
    mxfp8_small_m_gemm_push) instead of the cluster-barrier pull reduce; bit-identical outputs. "1" / "0" force it;
    "auto" (default) pushes at attention tensor-parallel size >= _PUSH_REDUCE_AUTO_MIN_TP, and outside a server (no
    TP group: kernel tests, tools) takes the kernel default, push."""
    from sglang.srt.environ import envs

    mode = str(envs.SGLANG_MXFP8_SMALL_M_PUSH_REDUCE.get()).strip().lower()
    if mode in ("1", "true", "on"):
        return True
    if mode in ("0", "false", "off"):
        return False
    from sglang.srt.distributed.parallel_state import model_parallel_is_initialized

    if not model_parallel_is_initialized():
        return True
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_size >= _PUSH_REDUCE_AUTO_MIN_TP


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def select_mxfp8_small_m_config(
    m: int, n: int, k: int
) -> Optional[Tuple[int, int, int]]:
    if k % 128 != 0 or m <= 0:
        return None
    if m <= 8:
        return _SM100_SMALL_M_CONFIGS_LE8.get((n, k))
    if m <= 16:
        return _SM100_SMALL_M_CONFIGS_LE16.get((n, k))
    return None


def can_use_mxfp8_small_m_gemm_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
) -> Optional[Tuple[int, int, int]]:
    if not (
        x.is_cuda
        and w.is_cuda
        and x_scale.is_cuda
        and w_scale.is_cuda
        and x.device == w.device == x_scale.device == w_scale.device
        and is_supported_arch()
        and x.dtype == torch.float8_e4m3fn
        and w.dtype == torch.float8_e4m3fn
        and x_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and w_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and x.ndim == 2
        and w.ndim == 2
        and x.is_contiguous()
        and w.is_contiguous()
        and x_scale.is_contiguous()
        and w_scale.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x_scale.data_ptr() % 16 == 0
        and w_scale.data_ptr() % 16 == 0
    ):
        return None
    m, k = x.shape
    n, k_w = w.shape
    if k != k_w:
        return None
    cfg = select_mxfp8_small_m_config(m, n, k)
    if cfg is None:
        return None
    num_k_tiles = k // 128
    num_n_tiles = (n + 127) // 128
    if (
        x_scale.numel() < num_k_tiles * 512
        or w_scale.numel() < num_n_tiles * num_k_tiles * 512
    ):
        return None
    return cfg


@cache_once
def _jit_module(tok: int, stages: int, split_k: int, push_reduce: bool = True) -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_small_m_gemm_sm100 requires SM100 or SM103")
    args = make_cpp_args(tok, stages, split_k, is_arch_support_pdl(), push_reduce)
    return load_jit(
        "mxfp8_small_m_gemm_sm100",
        *args,
        cuda_files=["gemm/mxfp8_small_m_gemm_sm100.cuh"],
        cuda_wrappers=[("run", f"mxfp8_small_m_gemm<{args}>")],
    )


def mxfp8_small_m_gemm_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    tok: int = 8,
    stages: int = 6,
    split_k: int = 6,
    push_reduce: Optional[bool] = None,
) -> torch.Tensor:
    """push_reduce (None: SGLANG_MXFP8_SMALL_M_PUSH_REDUCE): split-K reduce by st.async push into the leader CTA
    where it pays (see kUsePushReduce), else the cluster-barrier pull reduce; the outputs are bit-identical."""
    if push_reduce is None:
        push_reduce = default_push_reduce()
    m = x.shape[0]
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_module(tok, stages, split_k, push_reduce).run(
        out,
        x,
        x_scale.view(torch.uint8).reshape(-1),
        w,
        w_scale.view(torch.uint8).reshape(-1),
    )
    return out
