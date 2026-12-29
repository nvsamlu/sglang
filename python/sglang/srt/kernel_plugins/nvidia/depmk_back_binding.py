"""depmk-1 (campaign) DEP-S2: GLM-5.4's attention-TP1 (DEP, 64 local heads) back pair in one launch.

``SGLANG_DEPMK_BACK=1`` runs, on a captured decode / target-verify call of 1-16 rows whose o_proj is the
FlashInfer CuTe-DSL MXFP8 linear at attention TP 1 (no megakernel output slot, no gate, no LoRA; an armed push stays unused), W_UV +
the MXFP8 quantization + o_proj as ONE persistent kernel (sgl-nvidia-mega ``glm5_4/sm103/persist/dep_back``) in
place of stock's ``bf16_bmm_small_m_mxfp8`` (rows <= 8; rows 9-16: bf16 bmm + mxfp8_quantize) -> FlashInfer split-K
MXFP8 GEMM. It reads the served tensors in place (o_proj.weight by TMA, o_proj.weight_scale_inv_swizzled, the w_vc
storage): no extra weight memory. Bit-identical to stock at rows <= 8 and to the stock-arithmetic operand at 9-16
(stock's nvjet + FlashInfer quantize there is a Q2 reorder of the same math).

Mode 2 also launches the h64 attention with its PDL trigger at entry (``early_trigger``).

``run`` returns the [rows, 6144] o_proj output or None (stock; nothing launched). Kernels compile and the per-device
runner (two 256 KB Lamport X halves + a phase counter) is made outside stream capture (the graph runner's eager
warmups); a first sight inside a capture returns None. The ``depmk_back`` set_internal_state key flips the env and
recaptures the target decode / verify graphs (same-server A/B).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

HIDDEN = 6144
HEADS = 64
KV_LORA = 512
V_DIM = 256
MAX_ROWS = 16

_runners: Dict[Any, Any] = {}
_noted = set()
_broken = [False]
# Launches recorded (graph captures count once per capture).
engaged_calls = 0


def mode() -> int:
    """0 stock; 1 the DepBack pair; 2 the pair + the h64 attention's PDL trigger at entry (the pair's CTAs start
    streaming o_proj / W_UV weights into the SMs the attention leaves idle)."""
    return int(envs.SGLANG_DEPMK_BACK.get() or 0)


def early_trigger(num_rows: int) -> bool:
    """Whether the h64 attention ahead of a DepBack call should trigger its dependent at entry (mode 2)."""
    return mode() >= 2 and 1 <= num_rows <= MAX_ROWS and not _broken[0]


def _note(key, msg):
    if key not in _noted:
        _noted.add(key)
        logger.info("depmk back: %s", msg)


def _ineligible(module, attn_output: torch.Tensor, forward_batch) -> Optional[str]:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input
    from sglang.srt.model_executor.runner import get_is_capture_mode

    fm = forward_batch.forward_mode
    if not (fm.is_decode() or fm.is_target_verify()):
        return "mode"
    if not get_is_capture_mode() or is_batch_invariant_mode_enabled():
        return "not captured / batch invariant"
    x = attn_output
    if x.dtype != torch.bfloat16 or x.dim() != 3 or tuple(x.shape[1:]) != (HEADS, KV_LORA):
        return f"input {tuple(x.shape)} {x.dtype}"
    rows = int(x.shape[0])
    if not 1 <= rows <= MAX_ROWS:
        return f"rows {rows}"
    if x.stride(2) != 1 or x.stride(0) % 8 or x.stride(1) % 8 or x.data_ptr() % 16:
        return "input strides"
    w_vc = getattr(module, "w_vc", None)
    if w_vc is None or w_vc.dtype != torch.bfloat16 or tuple(w_vc.shape) != (HEADS, KV_LORA, V_DIM):
        return "w_vc"
    if not w_vc.transpose(1, 2).is_contiguous():
        return "w_vc storage"
    # An armed o_proj push (v7.6d: auto at DEP) is left unconsumed: the FFN-input boundary then finds nothing
    # pre-pushed and reduces the returned tensor as a plain partial (the push-off path; push is bitwise to it).
    from sglang.srt.runtime_context import get_forward

    slots = get_forward().megakernel_slots
    if slots is not None and getattr(slots, "attention_output_projection", None) is not None:
        return "megakernel output slot"
    o = module.o_proj
    if getattr(o, "tp_size", 1) != 1 or getattr(o, "bias", None) is not None:
        return "o_proj tp / bias"
    if not accepts_mxfp8_swizzled_input(o):
        return "o_proj not MXFP8 swizzled"
    qm = getattr(o, "quant_method", None)
    if not qm.mxfp8_dense_backend.is_flashinfer_cutedsl():
        return "o_proj backend not cute-dsl"
    w = o.weight
    if w.dtype != torch.float8_e4m3fn or tuple(w.shape) != (HIDDEN, HEADS * V_DIM) or not w.is_contiguous():
        return "o_proj weight"
    s = getattr(o, "weight_scale_inv_swizzled", None)
    if s is None or not s.is_contiguous() or s.numel() * s.element_size() < HIDDEN * HEADS * V_DIM // 32:
        return "o_proj swizzled scales"
    return None


def _runner(device):
    r = _runners.get(device)
    if r is None:
        from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back import DepRunner

        r = DepRunner(device)
        _runners[device] = r
        logger.info("depmk back: runner on %s (NV %d, grid %d)", device, r.nv, r.cfg(8).grid)
    return r


def run(module, attn_output: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The o_proj output [rows, 6144] bf16 of W_UV + MXFP8 + o_proj, or None (stock)."""
    global engaged_calls
    if mode() not in (1, 2) or _broken[0]:
        return None
    why = _ineligible(module, attn_output, forward_batch)
    if why is not None:
        _note(("skip", why), f"stock ({why})")
        return None
    rows = int(attn_output.shape[0])
    tok = 8 if rows <= 8 else 16
    dev = attn_output.device
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        r = _runners.get(dev)
        if r is None or (tok, False) not in r._k:
            if capturing:
                _note(("first-in-capture", tok), f"tok {tok} first seen inside a capture: stock for that graph")
                return None
            r = _runner(dev)
            r.kernel(tok)
        o = module.o_proj
        wo = o.weight
        so = o.weight_scale_inv_swizzled
        wv = module.w_vc.transpose(1, 2)
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
        r.run(tok, wo, so, wv, attn_output, rows, out)
    except Exception as e:  # noqa: BLE001
        _broken[0] = True
        logger.exception("depmk back: disabled after an error (%r); stock from now on", e)
        return None
    engaged_calls += 1
    _note(("on", tok), f"engaged (tok {tok}, first rows {rows})")
    return out
