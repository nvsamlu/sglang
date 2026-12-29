"""plmk-3 arm for plmk-2's SGLANG_PLMK2_BACK=2 hook (campaign, A/B stage): the fused back pair at 4 heads/rank (TP16).

Served by ``SGLANG_PLMK2_BACK=2 SGLANG_PLMK2_BACK_IMPL=sglang.srt.kernel_plugins.nvidia.plmk3_tp_back``.
On captured decode / target-verify steps at 4 query heads per rank (TP16), 1-16 rows, with the o_proj push into the
one-shot TP plane armed, one kernel (``sgl_nvidia_mega.glm5_4.sm103.persist.back_tc``, heads 4, grid 96 O + 32 V
CTAs) runs W_UV + the MXFP8 o_proj-input quantization + o_proj and pushes the o_proj partial into the plane, in place
of ``bf16_bmm_small_m_mxfp8`` -> ``mxfp8_small_m_gemm_push_sm100``. The stock FFN-input boundary
(``all_reduce_residual_norm_prepushed``) consumes it unchanged (plmk2_register). Bit-identical to stock (bench W16:
eager rows 1-16 and graphs 1/6/12 equal; 48k fuzz launches clean). Weights are packed and kernels compiled only
outside stream capture (capture-mode warmup); a call first seen while capturing runs stock.

Only heads 4 is served here (TP16); TP8 is plmk-2's mode 1. ``SGLANG_PLMK3_PAIR_MIN_ROWS`` (default 1) and
``SGLANG_PLMK3_PAIR_MAX_ROWS`` (default 16) bound the rows served.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.kernel_plugins.nvidia import plmk2_back_binding as hb

logger = logging.getLogger(__name__)

HEADS = 4
HIDDEN = 6144
K_O = HEADS * 256

_runner: Dict[Any, Any] = {}
_packed: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_bt: Any = None
_seen = set()
_why_seen = set()


def _rows_bounds() -> Tuple[int, int]:
    lo = int(os.environ.get("SGLANG_PLMK3_PAIR_MIN_ROWS", "1") or 1)
    hi = int(os.environ.get("SGLANG_PLMK3_PAIR_MAX_ROWS", "16") or 16)
    return lo, min(hi, 16)


def _back_tc():
    global _bt
    if _bt is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.persist import back_tc

            _bt = back_tc
        except ImportError as e:
            logger.warning("plmk-3 arm: back_tc is not importable (%s): stock back pair.", e)
            _bt = False
    return _bt or None


def _why(module, forward_batch, rows: int, gate) -> Optional[str]:
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input

    lo, hi = _rows_bounds()
    if not lo <= rows <= hi:
        return f"{rows} rows (plmk-3 arm serves {lo}-{hi})"
    why = hb.eligible_common(module, forward_batch, rows, gate, HEADS)
    if why is not None:
        return why
    if getattr(module, "dcp_size", 1) != 1 or getattr(module, "use_deep_gemm_bmm", False):
        return "DCP / DeepGEMM bmm"
    w_vc = getattr(module, "w_vc", None)
    if (
        w_vc is None
        or w_vc.dtype != torch.bfloat16
        or tuple(w_vc.shape) != (HEADS, 512, 256)
        or not w_vc.transpose(1, 2).is_contiguous()
    ):
        return "w_vc layout"
    o_proj = getattr(module, "o_proj", None)
    w = getattr(o_proj, "weight", None)
    if (
        w is None
        or tuple(w.shape) != (HIDDEN, K_O)
        or w.dtype != torch.float8_e4m3fn
        or not w.is_contiguous()
        or getattr(o_proj, "weight_scale_inv_swizzled", None) is None
        or not accepts_mxfp8_swizzled_input(o_proj)
    ):
        return "o_proj is not the MXFP8 small-M GEMM's"
    return None


def _decline(why: str) -> None:
    if why not in _why_seen:
        _why_seen.add(why)
        logger.info("plmk-3 arm declined a slot (stock runs): %s", why)
    return None


def claims(module, forward_batch, rows: int, attention_output_gate) -> bool:
    # At 4 heads the mega back unit has no W_UV fold to withhold; answer honestly anyway.
    try:
        return _why(module, forward_batch, rows, attention_output_gate) is None
    except Exception:  # noqa: BLE001
        return False


def run(module, attn_output: torch.Tensor, forward_batch, attention_output_gate) -> Optional[torch.Tensor]:
    x = attn_output
    rows = int(x.shape[0])
    why = _why(module, forward_batch, rows, attention_output_gate)
    if why is not None:
        return _decline(why)
    if not (
        x.dim() == 3
        and tuple(x.shape[1:]) == (HEADS, 512)
        and x.dtype == torch.bfloat16
        and x.stride(2) == 1
        and (x.stride(0) * 2) % 16 == 0
        and (x.stride(1) * 2) % 16 == 0
        and x.data_ptr() % 16 == 0
    ):
        return _decline(f"attention output {tuple(x.shape)} stride {tuple(x.stride())}")
    bt = _back_tc()
    if bt is None:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    device = x.device
    runner = _runner.get(device)
    if runner is None:
        if capturing:
            return _decline("runner first seen while capturing")
        runner = _runner[device] = bt.BackRunner(device, HEADS)
    o_proj = module.o_proj
    key = (o_proj.weight.data_ptr(), module.w_vc.data_ptr())
    blobs = _packed.get(key)
    if blobs is None:
        if capturing:
            return _decline("layer weights first seen while capturing")
        so = o_proj.weight_scale_inv_swizzled.view(torch.uint8).reshape(-1)
        blobs = runner.pack(o_proj.weight.view(torch.uint8), so, module.w_vc.transpose(1, 2))
        _packed[key] = blobs
    pl = hb._plane_args(device)
    if pl is None:
        return _decline("plane args first seen while capturing")
    tok = 8 if rows <= 8 else 16
    mcast = pl["mc"] != 0
    if (tok, bt.OUT_PUSH, pl["world"], mcast) not in runner._k:
        if capturing:
            return _decline(f"tok {tok} kernel first seen while capturing")
        runner.kernel(tok, bt.OUT_PUSH, pl["world"], mcast)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    runner.run(tok, bt.OUT_PUSH, pl["world"], mcast, blobs[0], blobs[1], x, rows, peers=pl["peers"], mc=pl["mc"],
               actr=pl["actr"], slot_bytes=pl["slot_bytes"], rank=pl["rank"])
    push = module.o_proj_push
    module.o_proj_push = None
    push.plmk2_register(out, (x,))
    hb.engaged_calls += 1
    what = (tok, pl["world"], mcast)
    if what not in _seen:
        _seen.add(what)
        logger.info("plmk-3 arm engaged: heads 4 W_UV + MXFP8 + o_proj + one-shot push, tok %d world %d%s",
                    tok, pl["world"], " multicast" if mcast else "")
    return out
