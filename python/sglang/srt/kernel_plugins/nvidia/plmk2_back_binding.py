"""Binding of plmk-2's fused back pair into GLM LoopLM's absorbed MLA decode (campaign, A/B stage).

``SGLANG_PLMK2_BACK=1``: on captured decode / target-verify steps at 8 query heads per rank (TP8) with 1-16 rows,
one kernel (``sgl_nvidia_mega.glm5_4.sm103.persist.back_tc``) runs W_UV + the MXFP8 o_proj-input quantization +
o_proj and pushes the o_proj partial into the TP push plane, in place of ``bf16_bmm_small_m_mxfp8`` ->
``mxfp8_small_m_gemm_push_sm100``. Same arithmetic and the same pushed bytes as that pair (one-shot plane; the
FFN-input boundary consumes it unchanged). It engages only where the layer's o_proj push is armed and the plane is
one-shot at this row count; anything else runs stock. A slot it serves does not offer W_UV to the GLM-5.4 mega back
unit (``SGLANG_GLM54_MEGA_BACK=2``), whose attention still runs.

Weights are repacked once per layer (o_proj: SW128 image + scale atoms per CTA, ~13 MB; W_UV: fragment order,
2 MB) on the first eligible call outside stream capture; kernels compile there too, so a step first seen while
capturing runs stock. Measurement switch: the ``plmk2_back`` set_internal_state key (recaptures).

``SGLANG_PLMK3_BACK_H4=1`` (with ``SGLANG_PLMK2_BACK=1``): calls at 4 query heads per rank (TP16) go to plmk-3's
``plmk3_tp_back`` (the same pair at heads 4, 1-16 rows, no row floor); 8-head calls keep this module's path.

``SGLANG_PLMK2_BACK=2``: the same two hook points, served by an external arm: the module named by
``SGLANG_PLMK2_BACK_IMPL`` (a dotted path importable in the server), which provides
  ``claims(module, forward_batch, rows, attention_output_gate) -> bool``: asked in forward_mla before the attention
      (rows = q_nope_out rows); True withholds W_UV from the mega back unit's fold, so ``run`` sees the plain
      attention output;
  ``run(module, attn_output, forward_batch, attention_output_gate) -> Optional[Tensor]``: at the W_UV call
      (attn_output [rows, H, 512] bf16, stock layout and strides); a returned [rows, 6144] bf16 tensor replaces
      W_UV + o_proj (forward_mla returns it as the o_proj output); None = stock. A tensor it returns must be
      registered on ``module.o_proj_push`` (then set module.o_proj_push = None):
        ``push.plmk2_register(out, keep_alive)``: the arm pushed the o_proj partial into the plane itself (as
            here); the stock FFN-input boundary reduces it (``out`` is used for the shape only);
        ``push.plmk2_defer(out, fn, keep_alive)``: the FFN-input boundary calls
            ``fn(plan, out, residual, forward_batch, ffn_input_mxfp8)`` in place of
            all_reduce_residual_norm_prepushed[_mxfp8] and returns its (normed, residual_out) or, when
            ffn_input_mxfp8, optionally (normed, residual_out, mxfp8, scales) (published as stock);
            gamma = plan.norm.weight, eps = plan.norm.variance_epsilon.
  ``eligible_common(module, forward_batch, rows, gate, heads)`` here is the shared gate (decode / verify under
  capture, push armed, one-shot plane, lease world == TP) an arm can reuse.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

HEADS = 8
MAX_ROWS = 16
HIDDEN = 6144
K_O = HEADS * 256

_runner: Dict[Any, Any] = {}
_packed: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_plane: Dict[Any, Any] = {}
_bt: Any = None
_engaged = set()
_declined = set()
# Launches recorded since the last reset (the plmk2_back switch resets it around a recapture).
engaged_calls = 0


def mode() -> int:
    return int(envs.SGLANG_PLMK2_BACK.get() or 0)


_ext_mod: Any = None


def _ext():
    """The SGLANG_PLMK2_BACK=2 arm's module, or None (logged once)."""
    global _ext_mod
    if _ext_mod is None:
        name = envs.SGLANG_PLMK2_BACK_IMPL.get() or ""
        try:
            import importlib

            _ext_mod = importlib.import_module(name)
            logger.info("plmk-2 hook: external back arm %s", name)
        except Exception as e:  # noqa: BLE001
            logger.warning("SGLANG_PLMK2_BACK=2 but SGLANG_PLMK2_BACK_IMPL=%r is not importable (%s): stock.", name, e)
            _ext_mod = False
    return _ext_mod or None


def _back_tc():
    global _bt
    if _bt is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.persist import back_tc

            _bt = back_tc
        except ImportError as e:
            logger.warning("SGLANG_PLMK2_BACK is set but back_tc is not importable (%s): stock back pair.", e)
            _bt = False
    return _bt or None


def decline(why: str) -> None:
    if why not in _declined:
        _declined.add(why)
        logger.info("plmk-2 fused back pair declined a slot (stock runs): %s", why)
    return None


def _note(what: str) -> None:
    global engaged_calls
    engaged_calls += 1
    if what not in _engaged:
        _engaged.add(what)
        logger.info("plmk-2 fused back pair engaged: %s", what)


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _lease():
    from sglang.srt.layers.quantization import mxfp4_flashinfer_trtllm_moe as m

    return getattr(m, "_fused_all_reduce_lease", None)


def eligible_common(module, forward_batch, rows: int, attention_output_gate, heads: int) -> Optional[str]:
    """The hook's shared gate for any arm: None when a fused back arm may serve this call, else the reason."""
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.communication import ar_fusion
    from sglang.srt.model_executor.runner import get_is_capture_mode

    fm = forward_batch.forward_mode
    if not (fm.is_decode() or fm.is_target_verify()):
        return "not a decode / verify step"
    if not get_is_capture_mode():
        return "eager step"
    if is_batch_invariant_mode_enabled():
        return "batch-invariant mode"
    if attention_output_gate is not None:
        return "attention output gate"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows (serves 1-{MAX_ROWS})"
    if getattr(module, "num_local_heads", None) != heads or getattr(module, "kv_lora_rank", None) != 512:
        return f"{getattr(module, 'num_local_heads', None)} local heads"
    push = getattr(module, "o_proj_push", None)
    if push is None or not hasattr(push, "plmk2_register"):
        return "o_proj push not armed"
    tp = get_parallel().tp_size
    if ar_fusion.get_registered_comm(tp) is None or ar_fusion.uses_two_shot(tp, rows):
        return f"push plane not one-shot at {rows} rows"
    lease = _lease()
    if lease is None or lease.world_size != tp:
        return "push plane lease"
    return None


def _ineligible(module, forward_batch, rows: int, attention_output_gate) -> Optional[str]:
    """None when the fused pair can serve this call, else the reason."""
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.communication import ar_fusion
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input
    from sglang.srt.model_executor.runner import get_is_capture_mode

    fm = forward_batch.forward_mode
    if not (fm.is_decode() or fm.is_target_verify()):
        return "not a decode / verify step"
    if not get_is_capture_mode():
        return "eager step"
    if is_batch_invariant_mode_enabled():
        return "batch-invariant mode"
    if attention_output_gate is not None:
        return "attention output gate"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows (serves 1-{MAX_ROWS})"
    lo = int(envs.SGLANG_PLMK2_BACK_MIN_ROWS.get() or 1)
    if rows < lo:
        return f"{rows} rows < SGLANG_PLMK2_BACK_MIN_ROWS {lo}"
    if getattr(module, "num_local_heads", None) != HEADS or getattr(module, "kv_lora_rank", None) != 512:
        return f"{getattr(module, 'num_local_heads', None)} local heads"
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
    push = getattr(module, "o_proj_push", None)
    if push is None or not hasattr(push, "plmk2_register"):
        return "o_proj push not armed"
    tp = get_parallel().tp_size
    if ar_fusion.get_registered_comm(tp) is None or ar_fusion.uses_two_shot(tp, rows):
        return f"push plane not one-shot at {rows} rows"
    lease = _lease()
    if lease is None or lease.world_size != tp:
        return "push plane lease"
    return None


def _h4(module):
    """SGLANG_PLMK3_BACK_H4=1 (with SGLANG_PLMK2_BACK=1): plmk-3's arm serves calls at 4 query heads per rank (TP16);
    None elsewhere (8 heads stay on this module's own path)."""
    if getattr(module, "num_local_heads", None) != 4 or not envs.SGLANG_PLMK3_BACK_H4.get():
        return None
    from sglang.srt.kernel_plugins.nvidia import plmk3_tp_back

    return plmk3_tp_back


def claims(module, forward_batch, rows: int, attention_output_gate) -> bool:
    """Whether run() will take this call (asked before the attention, to withhold the mega back unit's W_UV fold)."""
    m = mode()
    if m == 2:
        ext = _ext()
        try:
            return ext is not None and bool(ext.claims(module, forward_batch, rows, attention_output_gate))
        except Exception:  # noqa: BLE001
            return False
    if m != 1:
        return False
    try:
        h4 = _h4(module)
        if h4 is not None:
            return bool(h4.claims(module, forward_batch, rows, attention_output_gate))
        return _ineligible(module, forward_batch, rows, attention_output_gate) is None
    except Exception:  # noqa: BLE001
        return False


def _plane_args(device):
    pl = _plane.get(device)
    if pl is None:
        if _capturing():
            return None
        lease = _lease()
        data, control = lease.data, lease.control
        slots = data.push_slots
        peers = torch.tensor([t.data_ptr() for t in slots], dtype=torch.int64, device=device)
        mc = int(data.push_mc or 0)
        pl = dict(peers=peers, mc=mc, actr=control.epoch, slot_bytes=int(slots[0].shape[1]), rank=int(lease.rank),
                  world=int(lease.world_size))
        _plane[device] = pl
        logger.info("plmk-2 fused back pair: push plane world %d rank %d slot %d B multicast %s",
                    pl["world"], pl["rank"], pl["slot_bytes"], bool(mc))
    return pl


def run(module, attn_output: torch.Tensor, forward_batch, attention_output_gate) -> Optional[torch.Tensor]:
    """The layer's o_proj output placeholder after the fused pair pushed its partial (the FFN-input boundary
    reduces it), or None for stock."""
    m = mode()
    if m == 2:
        ext = _ext()
        return None if ext is None else ext.run(module, attn_output, forward_batch, attention_output_gate)
    if m != 1:
        return None
    h4 = _h4(module)
    if h4 is not None:
        return h4.run(module, attn_output, forward_batch, attention_output_gate)
    rows = int(attn_output.shape[0])
    why = _ineligible(module, forward_batch, rows, attention_output_gate)
    if why is not None:
        return decline(why)
    x = attn_output
    if not (
        x.dim() == 3
        and tuple(x.shape[1:]) == (HEADS, 512)
        and x.dtype == torch.bfloat16
        and x.stride(2) == 1
        and (x.stride(0) * 2) % 16 == 0
        and (x.stride(1) * 2) % 16 == 0
        and x.data_ptr() % 16 == 0
    ):
        return decline(f"attention output {tuple(x.shape)} stride {tuple(x.stride())}")
    bt = _back_tc()
    if bt is None:
        return None
    device = x.device
    runner = _runner.get(device)
    if runner is None:
        if _capturing():
            return None
        runner = _runner[device] = bt.BackRunner(device, HEADS)
    o_proj = module.o_proj
    key = (o_proj.weight.data_ptr(), module.w_vc.data_ptr())
    blobs = _packed.get(key)
    if blobs is None:
        if _capturing():
            return None
        so = o_proj.weight_scale_inv_swizzled.view(torch.uint8).reshape(-1)
        blobs = runner.pack(o_proj.weight.view(torch.uint8), so, module.w_vc.transpose(1, 2))
        _packed[key] = blobs
    pl = _plane_args(device)
    if pl is None:
        return None
    tok = 8 if rows <= 8 else 16
    mcast = pl["mc"] != 0
    if (tok, bt.OUT_PUSH, pl["world"], mcast) not in runner._k:
        if _capturing():
            return None
        runner.kernel(tok, bt.OUT_PUSH, pl["world"], mcast)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    runner.run(tok, bt.OUT_PUSH, pl["world"], mcast, blobs[0], blobs[1], x, rows, peers=pl["peers"], mc=pl["mc"],
               actr=pl["actr"], slot_bytes=pl["slot_bytes"], rank=pl["rank"])
    push = module.o_proj_push
    module.o_proj_push = None
    push.plmk2_register(out, (x,))
    _note(f"W_UV + MXFP8 + o_proj + one-shot push, tok {tok}{' multicast' if mcast else ''}")
    return out
