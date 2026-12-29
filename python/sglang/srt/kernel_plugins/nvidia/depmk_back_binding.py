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

depmk-2 DepBack-wide (value bit 2, e.g. ``SGLANG_DEPMK_BACK=6`` = 2 + wide; bit 3, e.g. 14: + the h64 attention
triggers DBW-V at entry at those rows and DBW-V's CTAs on the idle SMs prefetch o_proj's first half into L2; bits 6-7
with 8: that prefetch's depth, 64 = none, 128 = a quarter, 192 = an eighth; bit 9 (512): wide only to 64 rows):
captured decode / verify calls of 17-128 (17-64 with bit 9)
rows run sgl-nvidia-mega's ``persist/dep_back_wide_v`` DBW-V (tcgen05 W_UV + the stock MXFP8 quantization in one
kernel, bitwise to stock's nvjet bmm + mxfp8_quantize_swizzled) and then ``persist/dep_back_wide`` DBW-O (a persistent
split-K 2 o_proj, operand TMA-multicast across the m-tiles of a cluster, whose weight ring fills from landing, i.e.
while DBW-V runs) in place of stock's bmm -> FlashInfer MXFP8 linear (quantize + autotuned GEMM). Numerics: the same
MXFP8 operand; the o_proj fp32 reduction order is a split-K 2 GEMM's (Q2 against whichever tactic FlashInfer's
autotune picked).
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
WIDE_MAX_ROWS = 128

_runners: Dict[Any, Any] = {}
_wide_runners: Dict[Any, Any] = {}
_noted = set()
_broken = [False]
# Launches recorded (graph captures count once per capture).
engaged_calls = 0
wide_calls = 0


def _value() -> int:
    return int(envs.SGLANG_DEPMK_BACK.get() or 0)


def mode() -> int:
    """Bits 0-1: 0 stock; 1 the DepBack pair; 2 the pair + the h64 attention's PDL trigger at entry (the pair's CTAs
    start streaming o_proj / W_UV weights into the SMs the attention leaves idle). Rows 1-16."""
    return _value() & 3


def wide() -> int:
    """Bit 2 (depmk-2): 1 = DepBack-wide at 17-128 rows (DBW-V -> DBW-O)."""
    return (_value() >> 2) & 1


def wide_early() -> int:
    """Bit 3 (depmk-2, with bit 2): the h64 attention triggers DBW-V at entry; the DBW-V CTAs that land on the SMs
    the attention leaves idle prefetch o_proj's leading K-blocks into L2 while it runs."""
    return (_value() >> 3) & 1


def wide_o() -> int:
    """Bits 4-5 (depmk-2, with bit 2): the o_proj kernel of DepBack-wide: 0 DBW-O (split-K 2, 96 CTAs); 1 DBW-O2 with
    2 m-tiles per CTA x split-K 4 (96 CTAs, cluster DSMEM reduce-scatter); 2 DBW-O2 3 m-tiles x split-K 8 (128 CTAs)."""
    return (_value() >> 4) & 3


_O2_CFG = {1: (2, 4), 2: (3, 8)}


def wide_max_rows() -> int:
    """Bit 9 (512, depmk-2, with bit 2): DepBack-wide only up to 64 rows (65-128 rows stock)."""
    return 64 if (_value() >> 9) & 1 else WIDE_MAX_ROWS


def wide_pf_kb() -> int:
    """Bits 6-7 (depmk-2, with bits 2 + 3): DBW-V's o_proj L2 prefetch depth in K-blocks per K half: 0 -> 32 (50 MB),
    1 -> none (the early trigger alone), 2 -> 16 (25 MB), 3 -> 8 (12.6 MB)."""
    return (32, 0, 16, 8)[(_value() >> 6) & 3]


def early_trigger(num_rows: int) -> bool:
    """Whether the h64 attention ahead of a DepBack call should trigger its dependent at entry (mode 2)."""
    if _broken[0]:
        return False
    if mode() >= 2 and 1 <= num_rows <= MAX_ROWS:
        return True
    return bool(wide() and wide_early() and MAX_ROWS < num_rows <= wide_max_rows())


def _idle_sms(rows: int, device) -> int:
    """SMs the h64 attention leaves free at `rows` (1 CTA per SM; CTAs = rows x splits of the SM103 table)."""
    from sglang.srt.layers.attention.dsa.dsa_loop import FUSED_H64_SPLITS

    splits = next(c[1] for c in FUSED_H64_SPLITS if rows <= c[0])
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(0, min(sms - rows * splits, 128))


def _note(key, msg):
    if key not in _noted:
        _noted.add(key)
        logger.info("depmk back: %s", msg)


def _ineligible(module, attn_output: torch.Tensor, forward_batch, lo: int = 1, hi: int = MAX_ROWS) -> Optional[str]:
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
    if not lo <= rows <= hi:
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


def _wide_runner(device, osel: int = 0):
    key = (device, osel)
    r = _wide_runners.get(key)
    if r is None:
        from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back_wide import WideRunner, tok_for
        from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back_wide_v import VRunner

        if osel in _O2_CFG:
            from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back_wide2 import WideRunner2

            mt, s = _O2_CFG[osel]
            ro = WideRunner2(device, mt=mt, s=s)
            otok = ro.tok_for
        else:
            ro = WideRunner(device)
            otok = tok_for
        vr = next((v[0] for k, v in _wide_runners.items() if k[0] == device), None) or VRunner(device)
        r = (vr, ro, otok)
        _wide_runners[key] = r
        logger.info("depmk back wide: DBW-V + %s runners on %s", type(ro).__name__ + str(_O2_CFG.get(osel, "")),
                    device)
    return r


def run_wide(module, attn_output: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """depmk-2: 17-128 rows: DBW-V (tcgen05 W_UV + the stock MXFP8 quantization, bitwise to nvjet bmm +
    mxfp8_quantize_swizzled) -> DBW-O (persistent split-K 2 o_proj, operand multicast); the o_proj output
    [rows, 6144] bf16, or None (stock)."""
    global wide_calls
    why = _ineligible(module, attn_output, forward_batch, MAX_ROWS + 1, wide_max_rows())
    if why is None:
        from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back_wide_v import VRunner

        if not VRunner.ok(module.w_vc.transpose(1, 2), attn_output):
            why = "DBW-V operand"
    if why is not None:
        _note(("wide-skip", why), f"wide: stock ({why})")
        return None
    from sgl_nvidia_mega.glm5_4.sm103.persist.dep_back_wide import tok_for

    rows = int(attn_output.shape[0])
    tok = tok_for(rows)
    dev = attn_output.device
    pf_kb = wide_pf_kb()
    pf = _idle_sms(rows, dev) if wide_early() and pf_kb else 0
    osel = wide_o()
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        r = _wide_runners.get((dev, osel))
        otok = r[2](rows) if r is not None else None
        if r is None or r[0].key(tok, False, pf, pf_kb) not in r[0]._k or (otok, False) not in r[1]._k:
            if capturing:
                _note(("wide-first-in-capture", tok, osel), f"wide: tok {tok} first seen inside a capture: stock there")
                return None
            r = _wide_runner(dev, osel)
            otok = r[2](rows)
            r[0].kernel(tok, False, pf, pf_kb)
            r[1].kernel(otok)
        rv, ro, _ = r
        o = module.o_proj
        q = torch.empty((rows, HEADS * V_DIM), dtype=torch.uint8, device=dev)
        sc = torch.empty((128 * HEADS * V_DIM // 32,), dtype=torch.uint8, device=dev)
        rv.run(tok, module.w_vc.transpose(1, 2), attn_output, q, sc, pf=pf, wo=o.weight, pf_kb=pf_kb)
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
        ro.run(otok, o.weight.view(torch.uint8), o.weight_scale_inv_swizzled, q, sc, rows, out)
    except Exception as e:  # noqa: BLE001
        _broken[0] = True
        logger.exception("depmk back wide: disabled after an error (%r); stock from now on", e)
        return None
    wide_calls += 1
    _note(("wide-on", tok, osel, pf, pf_kb), f"wide engaged (tok {tok}, o {osel}, pf {pf} x {pf_kb} KB-blocks, first rows {rows})")
    return out


def run(module, attn_output: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The o_proj output [rows, 6144] bf16 of W_UV + MXFP8 + o_proj, or None (stock)."""
    global engaged_calls
    if _broken[0]:
        return None
    if wide() and int(attn_output.shape[0]) > MAX_ROWS:
        return run_wide(module, attn_output, forward_batch)
    if mode() not in (1, 2):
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
