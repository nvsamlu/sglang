"""Explicit input layout for a linear consuming prequantized MXFP8 activations."""

from typing import NamedTuple, Optional, Tuple, Union

import torch

from sglang.kernels.ops.quantization.mxfp8_input import (
    Mxfp8SwizzledInput as Mxfp8SwizzledInput,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.runtime_context import get_context, get_exec

_MXFP8_INPUT_ATTR = "_sglang_mxfp8_swizzled_input"


def attach_mxfp8_input(x: torch.Tensor, quant: Mxfp8SwizzledInput) -> None:
    setattr(x, _MXFP8_INPUT_ATTR, quant)


_QB_NORM_FOLD_ATTR = "_sglang_qb_norm_fold"


class QbNormFold(NamedTuple):
    """A pre-norm q_a whose RMSNorm + MXFP8 quant run in q_b's GEMM prologue
    (SGLANG_GLM_LOOP_QB_NORM_FOLD; mxfp8_small_m_gemm_rmsnorm_sm100)."""

    gamma: torch.Tensor
    eps: float
    config: Tuple[int, int, int]


def attach_qb_norm_fold(x: torch.Tensor, fold: QbNormFold) -> None:
    setattr(x, _QB_NORM_FOLD_ATTR, fold)


def take_qb_norm_fold(x) -> Optional[QbNormFold]:
    return getattr(x, _QB_NORM_FOLD_ATTR, None)


def take_mxfp8_input(x, layer):
    quant = getattr(x, _MXFP8_INPUT_ATTR, None)
    if quant is None:
        return x
    if not isinstance(x, torch.Tensor) or quant.data.shape != x.shape:
        return x
    if not accepts_mxfp8_swizzled_input(layer):
        return x
    return quant


def accepts_mxfp8_swizzled_input(linear, qm=None) -> bool:
    """Whether a linear can consume the explicit 128x4 producer contract."""
    if qm is None:
        qm = getattr(linear, "quant_method", None)
    backend = getattr(qm, "mxfp8_dense_backend", None)
    return bool(
        backend is not None
        and not getattr(qm, "use_marlin", False)
        and (
            getattr(qm, "use_mxfp8", False)
            or (
                getattr(qm, "block_fp8_as_mxfp8", False)
                and getattr(linear, "block_fp8_mxfp8_ready", False)
            )
        )
        and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
    )


def accepts_mxfp8_deepgemm_input(linear, qm=None) -> bool:
    """Whether a linear takes a ``(q, scale)`` pair with DeepGEMM's packed UE8M0 scales."""
    from sglang.srt.layers import deep_gemm_wrapper

    if qm is None:
        qm = getattr(linear, "quant_method", None)
    backend = getattr(qm, "mxfp8_dense_backend", None)
    weight = getattr(linear, "weight", None)
    return bool(
        backend is not None
        and backend.is_deep_gemm()
        and getattr(qm, "use_mxfp8", False)
        and not getattr(qm, "use_marlin", False)
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and weight is not None
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % 128 == 0
    )


def batch_invariant_or_deterministic() -> bool:
    """The batch-invariant mode or ``--enable-deterministic-inference``."""
    if is_batch_invariant_mode_enabled():
        return True
    # Kernel tests and offline tools run without a published exec config.
    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().deterministic.enable_deterministic_inference


def deepgemm_pair_takes_flashinfer() -> bool:
    """Whether a DeepGEMM producer feeding a FlashInfer linear writes FlashInfer's
    128x4 scales; batch-invariant and deterministic modes keep the DeepGEMM GEMM."""
    return not batch_invariant_or_deterministic()


def deepgemm_mxfp8_linear_input(
    data: torch.Tensor, scale: torch.Tensor
) -> Union[Tuple[torch.Tensor, torch.Tensor], Mxfp8SwizzledInput]:
    """A filled producer pair as a linear's input."""
    if scale.dim() == 4:
        return Mxfp8SwizzledInput(data, scale.view(torch.uint8).view(-1))
    return data, scale


def zero_deepgemm_mxfp8_scale_rows(scale: torch.Tensor, start: int) -> None:
    """Zero the scales of rows ``start:`` in either producer scale layout."""
    if scale.dim() != 4:
        scale[start:].zero_()
        return
    tile, row = divmod(start, 128)
    if row:
        quarter, lane = divmod(row, 32)
        scale[tile, :, lane:, quarter].zero_()
        scale[tile, :, :, quarter + 1 :].zero_()
        tile += 1
    scale[tile:].zero_()
