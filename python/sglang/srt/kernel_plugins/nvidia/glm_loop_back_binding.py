"""Binding of sgl-nvidia-mega's GLM-5.4 back unit into GLM LoopLM's split decode.

The back unit (``sgl_nvidia_mega.glm5_4.sm103.attention.back_attn``) is one kernel for a
decode slot's sparse MLA over the FP8 Top-K prefix bank (plus the 128-token window bank of
a later-cycle slot), optionally followed by the W_UV fold and the MXFP8 o_proj-input
epilogue that stock runs as ``bf16_bmm_small_m_mxfp8``. ``SGLANG_GLM54_MEGA_BACK`` selects
it: 1 runs the attention only, 2 also folds W_UV; 0 (default) keeps stock.

It serves captured decode steps at 8 query heads per rank (TP8), 1-7 rows, on the raw
576 B FP8 KV rows path; any other step returns None before launching anything and runs
stock. The fold is a handshake inside one attention module's forward:

1. ``forward_absorb_core`` calls ``request_fold(vb_proj)`` before the attention call, only
   when it would itself have produced an MXFP8 o_proj input from the bf16 attention output.
2. ``dsa_loop.forward_split_decode`` calls ``decode``; with a pending request and mode 2 it
   writes the MXFP8 input and returns a placeholder that is never read.
3. ``forward_absorb_core`` calls ``take_fold()`` right after the attention call and hands
   the MXFP8 input to the o_proj when there is one.

Buffers (the seq_lens of INT_MAX and the zeroed swizzled scales whose tail rows must stay
zero) are allocated outside stream capture, so a step first seen while capturing runs
stock.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

HEADS = 8
MAX_ROWS = 7
KV_DIM = 576
TOPK = 2048
WINDOW = 128
V_COLS = HEADS * 256
_INT_MAX = 2**31 - 1

_kernel: Any = None
_seq_lens: Dict[Any, torch.Tensor] = {}
_scales: Dict[Tuple[Any, int, int], torch.Tensor] = {}
_fold_request: Optional[torch.Tensor] = None
_fold_result: Any = None
_engaged = set()
_declined = set()
# Launches since the last reset (the glm54_mega switch resets it around a recapture).
engaged_calls = 0


def mode() -> int:
    return int(envs.SGLANG_GLM54_MEGA_BACK.get() or 0)


def _back_attn():
    global _kernel
    if _kernel is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.attention import back_attn

            _kernel = back_attn
        except ImportError as e:
            logger.warning(
                "SGLANG_GLM54_MEGA_BACK is set but sgl_nvidia_mega.glm5_4 is not "
                "importable (%s): GLM-5.4 decode attention stays stock.",
                e,
            )
            _kernel = False
    return _kernel or None


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _in_capture_mode() -> bool:
    from sglang.srt.model_executor.runner import get_is_capture_mode

    return bool(get_is_capture_mode())


def decline(why: str) -> None:
    """Log once per reason why a captured step runs stock with the unit selected."""
    if why not in _declined:
        _declined.add(why)
        logger.info("GLM-5.4 mega back unit declined a slot (stock runs): %s", why)
    return None


def _note(what: str) -> None:
    global engaged_calls
    engaged_calls += 1
    if what not in _engaged:
        _engaged.add(what)
        logger.info("GLM-5.4 mega back unit engaged: %s", what)


def request_fold(vb_proj: Optional[torch.Tensor]) -> None:
    """Offer ``vb_proj`` ([8, 256, 512] bf16, contiguous: W_UV per head) to the next
    split decode of this forward; None withdraws any offer."""
    global _fold_request, _fold_result
    _fold_result = None
    _fold_request = (
        vb_proj
        if vb_proj is not None
        and vb_proj.dtype == torch.bfloat16
        and tuple(vb_proj.shape) == (HEADS, 256, 512)
        and vb_proj.is_contiguous()
        and vb_proj.data_ptr() % 16 == 0
        else None
    )


def take_fold():
    """The MXFP8 o_proj input the split decode wrote for the pending offer, else None;
    clears the offer either way."""
    global _fold_request, _fold_result
    result = _fold_result
    _fold_request = None
    _fold_result = None
    return result


def _as_rows(kv: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """A static MLA pool's ``[slots, 1, 576]`` buffer as the ``[slots, 576]`` rows it
    is (slot id = row id); anything else unchanged, for ``_rows_ok`` to judge."""
    if (
        kv is not None
        and kv.dim() == 3
        and kv.shape[1] == 1
        and kv.shape[2] == KV_DIM
        and kv.stride(2) == 1
        and kv.stride(0) == KV_DIM
    ):
        return kv.view(kv.shape[0], KV_DIM)
    return kv


def _layout(t: torch.Tensor) -> str:
    return f"{tuple(t.shape)} stride {tuple(t.stride())} {t.dtype}"


def _rows_ok(kv: torch.Tensor) -> bool:
    return (
        kv.dim() == 2
        and kv.shape[1] == KV_DIM
        and kv.dtype in (torch.float8_e4m3fn, torch.uint8)
        and kv.is_contiguous()
        and kv.data_ptr() % 16 == 0
    )


def _slots_ok(idx: torch.Tensor, rows: int, width: int) -> bool:
    return (
        idx.dtype == torch.int32
        and idx.dim() == 2
        and idx.shape[0] >= rows
        and idx.shape[1] >= width
        and idx.stride(-1) == 1
    )


def _query_ok(q: torch.Tensor, rows: int, dim: int) -> bool:
    return (
        q.dtype == torch.bfloat16
        and q.dim() == 3
        and q.shape[0] == rows
        and q.shape[1] == HEADS
        and q.shape[2] >= dim
        and q.stride(-1) == 1
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and q.data_ptr() % 16 == 0
    )


def decode(
    *,
    layer: Any,
    q: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
) -> Optional[torch.Tensor]:
    """The split decode's ``[rows, 8, 512]`` output from the back unit, or None for stock.
    With mode 2 and a pending fold offer the output is a placeholder: the MXFP8 o_proj
    input waits in ``take_fold()``."""
    global _fold_result
    m = mode()
    if m not in (1, 2):
        return None
    if not _in_capture_mode():
        return None  # eager steps stay stock
    rows = q.shape[0]
    kv_a, kv_b = _as_rows(kv_a), _as_rows(kv_b)
    heads = getattr(layer, "tp_q_head_num", None)
    if not 1 <= rows <= MAX_ROWS:
        return decline(f"{rows} rows (serves 1-{MAX_ROWS})")
    if heads != HEADS:
        return decline(f"{heads} query heads per rank (serves {HEADS})")
    if q_rope is None:
        return decline("no separate RoPE query")
    if not _query_ok(q, rows, 512):
        return decline(f"latent query {_layout(q)}")
    if not _query_ok(q_rope, rows, 64):
        return decline(f"RoPE query {_layout(q_rope)}")
    if not _rows_ok(kv_a):
        return decline(f"Top-K bank KV {_layout(kv_a)}")
    if not _slots_ok(idx_a, rows, TOPK):
        return decline(f"Top-K slots {_layout(idx_a)}")
    if (kv_b is None) != (idx_b is None):
        return decline("window bank KV and slots not given together")
    if kv_b is not None and not _rows_ok(kv_b):
        return decline(f"window bank KV {_layout(kv_b)}")
    if kv_b is not None and not _slots_ok(idx_b, rows, WINDOW):
        return decline(f"window slots {_layout(idx_b)}")
    kernel = _back_attn()
    if kernel is None:
        return None
    device = q.device
    seq_lens = _seq_lens.get(device)
    if seq_lens is None:
        if _capturing():
            return None
        seq_lens = torch.full((64,), _INT_MAX, dtype=torch.int32, device=device)
        _seq_lens[device] = seq_lens
    idx_a = idx_a[:rows]
    idx_b = None if idx_b is None else idx_b[:rows]
    dual = kv_b is not None
    vb_proj = _fold_request if m == 2 else None
    if vb_proj is not None and vb_proj.device == device:
        key = (device, int(getattr(layer, "layer_id", -1)), rows)
        scales = _scales.get(key)
        if scales is None:
            if _capturing():
                return None
            scales = torch.zeros(
                (kernel.scale_rows(rows, V_COLS),), dtype=torch.uint8, device=device
            )
            _scales[key] = scales
        q_out = torch.empty((rows, V_COLS), dtype=torch.float8_e4m3fn, device=device)
        kernel.decode(
            q,
            kv_a,
            idx_a,
            seq_lens,
            sm_scale,
            kv_b=kv_b,
            idx_b=idx_b,
            vb_proj=vb_proj,
            mx_out=(q_out, scales),
            bf16_out=False,
            q_rope=q_rope,
        )
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        _fold_result = Mxfp8SwizzledInput(q_out, scales)
        _note(f"attention + W_UV fold + MXFP8 ({'dual' if dual else 'single'} bank)")
        return q.new_empty((rows, HEADS, 512))
    out = kernel.decode(
        q, kv_a, idx_a, seq_lens, sm_scale, kv_b=kv_b, idx_b=idx_b, q_rope=q_rope
    )
    _note(f"attention ({'dual' if dual else 'single'} bank)")
    return out
