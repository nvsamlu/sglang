"""depk-3 (campaign) R3: GLM-5.4's attention-TP1 decode front in one launch.

``SGLANG_GLM54_DEP_FRONT=1`` runs, on a captured target-verify / decode slot of the
target model at 64 local heads (attention TP1: DEP) whose DSA indexer does not run, at
most 32 rows, the whole query side as one non-persistent 128-CTA kernel
(``sglang.kernels.ops.attention.glm54_front_qb_sm100``): qkv_a (split-K over the
input norm's MXFP8 hidden), the q_a / kv_a RMSNorms (q_a to MXFP8 as stock's
dual_rmsnorm_mxfp8 rounds it), q_b, the W_UK absorb, MRoPE, the e4m3 query
``[rows, 64, 576]`` and the e4m3 KV row store. It replaces stock's qkv_a GEMM,
fused_dual_rmsnorm_mxfp8_g32, q_b GEMM and the fused 64-head prep (W_UK + MRoPE + cast +
KV store, SGLANG_GLM_LOOP_H64_FUSED_WUK) on those slots.

``prepare`` (forward_mla.forward_absorb_prepare) returns a ``DepFrontPrep`` or None (stock,
nothing launched). The prep rides to the DSA backend as ``loop_mrope`` and is launched by
``dsa_loop.forward_fused_h64_decode`` right before the decode, which then PDL-overlaps it
like stock's FusedH64Prep. The slot's input norm (flagged ``_dep_front_tas`` at load)
triggers PDL at its start, so the front's weight prologue overlaps the norm.

Weights: the K-major W_UK copy (12.6 MB per physical layer; ``pack_wuk``) and, when the
linear keeps none, 128x4-swizzled MXFP8 weight scales, made at load
(``setup_model``) so they count before the KV pool is sized. ``SGLANG_GLM54_DEP_FRONT=2``
also compares each slot's first eager call against the stock kernels (logged).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

HIDDEN = 6144
Q_LORA = 2048
KV_LORA = 512
ROPE = 64
NOPE = 192
QKH = NOPE + ROPE
NA = Q_LORA + KV_LORA + ROPE
HEADS = 64
MAX_ROWS = 32
MIN_SMS = 128
# FlashInfer's 128x4 swizzled ue8m0 scales of a [<=128, HIDDEN] activation.
X_SCALE_BYTES = 128 * (HIDDEN // 32)

_layer_weights: Dict[int, Tuple[torch.Tensor, ...]] = {}
_workspace: Dict[Any, Tuple[Dict[str, torch.Tensor], torch.Tensor]] = {}
_noted = set()
_selftested = set()
# bytes, W_UK copies, scale copies made by setup_model
_extra_bytes = [0, 0, 0]
# Launches recorded (graph captures count once per capture).
engaged_calls = 0


def mode() -> int:
    return int(envs.SGLANG_GLM54_DEP_FRONT.get() or 0)


def _in_capture_mode() -> bool:
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode,
    )

    return bool(get_is_capture_mode())


# Row counts whose flagged norm triggered at its start (engagement record; logged once per new row count).
tas_rows = set()


def norm_trigger_at_start(rows: int) -> bool:
    """Whether a flagged input norm of ``rows`` rows triggers PDL at its start: the
    calls the front can follow (captured, <= 32 rows), from
    SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS rows up (a batch-size gate, length-blind)."""
    on = (
        mode() >= 1
        and bool(envs.SGLANG_GLM54_DEP_FRONT_TAS.get())
        and max(1, int(envs.SGLANG_GLM54_DEP_FRONT_TAS_MIN_ROWS.get() or 1))
        <= rows
        <= MAX_ROWS
        and _in_capture_mode()
    )
    if on and rows not in tas_rows:
        tas_rows.add(rows)
        logger.info(
            "GLM-5.4 DEP front TAS: norm triggers at start for %d rows (engaged rows %s)",
            rows,
            sorted(tas_rows),
        )
    return on


def _note(what: str) -> None:
    if what not in _noted:
        _noted.add(what)
        logger.info("GLM-5.4 DEP front engaged: %s", what)


def _decline(why: str) -> None:
    key = "decline:" + why
    if key not in _noted:
        _noted.add(key)
        logger.info("GLM-5.4 DEP front declined a slot (stock runs): %s", why)
    return None


def _plain_norm(norm, size: int) -> bool:
    from sglang.srt.layers.layernorm import RMSNorm

    w = getattr(norm, "weight", None)
    return (
        type(norm) is RMSNorm
        and getattr(norm, "has_weight", True)
        and not getattr(norm, "cast_x_before_out_mul", False)
        and getattr(norm, "variance_size_override", None) is None
        and w is not None
        and w.dtype == torch.bfloat16
        and tuple(w.shape) == (size,)
        and w.is_contiguous()
    )


def _mx_weight(linear, n: int, k: int) -> bool:
    from sglang.srt.layers.quantization.mxfp8_input import (
        accepts_mxfp8_swizzled_input,
    )
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        return False
    w = getattr(linear, "weight", None)
    s = getattr(linear, "weight_scale_inv", None)
    return (
        w is not None
        and s is not None
        and accepts_mxfp8_swizzled_input(linear)
        and getattr(linear, "weight_scale_inv_shuffled", None) is None
        and w.dtype == torch.float8_e4m3fn
        and tuple(w.shape) == (n, k)
        and w.is_contiguous()
        and s.element_size() == 1
        and tuple(s.shape) == (n, k // 32)
        and s.is_contiguous()
    )


def _swizzled_scales(linear) -> torch.Tensor:
    s = getattr(linear, "weight_scale_inv_swizzled", None)
    if s is not None and s.element_size() == 1 and s.is_contiguous():
        return s.view(torch.uint8).reshape(-1)
    from flashinfer import block_scale_interleave

    return (
        block_scale_interleave(linear.weight_scale_inv.data.view(torch.uint8).contiguous())
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
    )


def static_eligible(layer) -> Optional[str]:
    """None if decoder ``layer``'s attention is a slot the front serves (by shape and
    weights), else why not."""
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    attn = getattr(layer, "self_attn", None)
    if attn is None or getattr(layer, "is_linear_attn", False):
        return "no MLA attention"
    if getattr(attn, "is_nextn", False) or not getattr(attn, "skip_topk", False):
        return "indexer slot or NextN"
    if getattr(attn, "num_local_heads", None) != HEADS:
        return f"{getattr(attn, 'num_local_heads', None)} local heads (not attention TP1)"
    if not (
        getattr(attn, "q_lora_rank", None) == Q_LORA
        and attn.kv_lora_rank == KV_LORA
        and attn.qk_rope_head_dim == ROPE
        and attn.qk_nope_head_dim == NOPE
        and getattr(attn, "dcp_size", 1) == 1
        and not hasattr(attn, "q_a_proj")
        and not getattr(attn, "is_packed_weight", False)
        and getattr(attn, "attn_output_gate", None) is None
        and getattr(attn, "fused_qkv_a_proj_with_mqa", None) is not None
    ):
        return "attention shape or projection layout"
    if not (
        getattr(attn, "q_a_norm_mxfp8", False)
        and getattr(attn, "_skip_q_bf16_out", False)
        and getattr(layer.input_layernorm, "_attach_mxfp8_g32", False)
        and getattr(layer.input_layernorm, "_skip_bf16_out", False)
    ):
        return "stock q_a / input norms are not the MXFP8-only path"
    if not (
        _mx_weight(attn.fused_qkv_a_proj_with_mqa, NA, HIDDEN)
        and _mx_weight(attn.q_b_proj, HEADS * QKH, Q_LORA)
    ):
        return "qkv_a / q_b not plain row-major MXFP8 on a FlashInfer backend"
    w_kc = getattr(attn, "w_kc", None)
    if not (
        w_kc is not None
        and w_kc.dtype == torch.bfloat16
        and tuple(w_kc.shape) == (HEADS, NOPE, KV_LORA)
    ):
        return "W_UK not bf16 [64, 192, 512]"
    if not (
        _plain_norm(attn.q_a_layernorm, Q_LORA)
        and _plain_norm(attn.kv_a_layernorm, KV_LORA)
        and _plain_norm(layer.input_layernorm, HIDDEN)
    ):
        return "q_a / kv_a / input norms"
    rot = getattr(attn, "rotary_emb", None)
    if not (
        isinstance(rot, MRotaryEmbedding)
        and not rot.is_neox_style
        and rot.rotary_dim == rot.head_size == ROPE
        and getattr(rot, "axis_map", None) is not None
    ):
        return "rotary is not interleaved 64-dim MRoPE"
    dev = w_kc.device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] != 10:
        return "not SM10x"
    if torch.cuda.get_device_properties(dev).multi_processor_count < MIN_SMS:
        return f"fewer than {MIN_SMS} SMs"
    return None


def setup_model(model) -> int:
    """At load (precompile_kernels_after_loading): flag and pack every slot the front
    serves; returns how many."""
    if mode() < 1:
        return 0
    from sglang.kernels.ops.attention import glm54_front_qb_sm100 as fq
    from sglang.kernels.ops.layernorm.norm import RMSNormMode, precompile_rmsnorm

    count, why = 0, {}
    device = None
    for layer_id in range(model.start_layer, model.end_layer):
        layer = model.model.layers[layer_id]
        reason = static_eligible(layer)
        if reason is not None:
            why[reason] = why.get(reason, 0) + 1
            continue
        attn = layer.self_attn
        qkv_a, q_b = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj
        # The loader keeps w_kc [64, 192, 512] as a transposed view of a contiguous
        # [64, 512, 192]: then the K-major W_UK is that storage, not a copy.
        wuk = fq.pack_wuk(attn.w_kc)
        scales = (_swizzled_scales(qkv_a), _swizzled_scales(q_b))
        for t, src in ((wuk, attn.w_kc), (scales[0], qkv_a), (scales[1], q_b)):
            base = src if isinstance(src, torch.Tensor) else getattr(
                src, "weight_scale_inv_swizzled", None
            )
            if base is None or t.data_ptr() != base.data_ptr():
                _extra_bytes[0] += t.numel() * t.element_size()
                _extra_bytes[1 if src is attn.w_kc else 2] += 1
        _layer_weights[id(attn)] = (qkv_a.weight, scales[0], q_b.weight, scales[1], wuk)
        layer.input_layernorm._dep_front_tas = True
        attn._dep_front_ready = True
        device = attn.w_kc.device
        count += 1
    if count:
        for tok in (16, 32):
            fq._jit_module(tok, fq.stages_for(tok))
        precompile_rmsnorm(
            HIDDEN,
            torch.bfloat16,
            RMSNormMode.FUSED_ADD,
            False,
            mxfp8_g32=True,
            skip_bf16_out=True,
            pdl_trigger_at_start=True,
        )
        _buffers(device)
    logger.info(
        "GLM-5.4 DEP front: %d slots set up (extra weight bytes %.3f GB: W_UK copies "
        "%d, swizzled-scale copies %d); skipped: %s",
        count,
        _extra_bytes[0] / 2**30,
        _extra_bytes[1],
        _extra_bytes[2],
        why,
    )
    return count


def _buffers(device):
    from sglang.kernels.ops.attention import glm54_front_qb_sm100 as fq

    bufs = _workspace.get(device)
    if bufs is None:
        bufs = (
            fq.front_workspace(device, tok=32),
            torch.zeros((MAX_ROWS, NA), dtype=torch.bfloat16, device=device),
        )
        _workspace[device] = bufs
    return bufs


class DepFrontPrep:
    """One slot's front launch, run by ``dsa_loop.forward_fused_h64_decode`` right before
    the decode (``run``); ``q`` is its e4m3 query output."""

    front_prep = True
    wuk = None

    __slots__ = ("q", "write", "_args", "_kw")

    def __init__(self, q, write, args, kw):
        self.q, self.write, self._args, self._kw = q, write, args, kw

    def run(self) -> None:
        from sglang.kernels.ops.attention import glm54_front_qb_sm100 as fq

        fq.glm54_front_full(*self._args, **self._kw)


def build_prep(
    attn,
    x,
    positions: torch.Tensor,
    loc: torch.Tensor,
    kv: torch.Tensor,
    skip_loc: Optional[int],
    weights: Tuple[torch.Tensor, ...],
    buffers: Tuple[Dict[str, torch.Tensor], torch.Tensor],
    *,
    write=None,
) -> DepFrontPrep:
    """The launch for ``x`` (an ``Mxfp8SwizzledInput`` of ``rows`` rows) with ``attn``'s
    norms and rotary, ``weights`` from ``setup_model``, the e4m3 KV rows ``kv``
    ``[slots, 576]`` at ``loc`` ``[rows]``; the query is allocated here."""
    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    rows = x.data.shape[0]
    ws, qkv_scratch = buffers
    w_qkv, s_qkv, w_qb, s_qb, wuk = weights
    q = torch.empty(
        (rows, HEADS, KV_LORA + ROPE), dtype=torch.float8_e4m3fn, device=x.data.device
    )
    args = (
        x.data,
        x.scales,
        w_qkv,
        s_qkv,
        qkv_scratch[:rows],
        ws,
        attn.q_a_layernorm.weight,
        attn.kv_a_layernorm.weight,
        w_qb,
        s_qb,
        wuk,
        attn.rotary_emb.cos_sin_cache,
        positions,
        loc,
        kv,
        q,
    )
    kw = dict(
        eps_q=float(attn.q_a_layernorm.variance_epsilon),
        eps_k=float(attn.kv_a_layernorm.variance_epsilon),
        axis_bits=_mrope_axis_bits(attn.rotary_emb),
        skip_loc=-1 if skip_loc is None else int(skip_loc),
        write_qkv=False,
    )
    return DepFrontPrep(q, write, args, kw)


def prepare(
    attn,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    prev_topk_indices: Optional[torch.Tensor],
    *,
    backend,
) -> Optional[DepFrontPrep]:
    if mode() < 1 or not getattr(attn, "_dep_front_ready", False):
        return None
    fm = forward_batch.forward_mode
    if not (
        (fm.is_decode() or fm.is_target_verify())
        and _in_capture_mode()
        and not attn.should_run_indexer(prev_topk_indices)
    ):
        return None
    rows = hidden_states.shape[0]
    if not 1 <= rows <= MAX_ROWS:
        return None

    from sglang.srt.layers.attention.dsa import dsa_loop
    from sglang.srt.layers.quantization.mxfp8_input import (
        Mxfp8SwizzledInput,
        take_mxfp8_input,
    )

    layer = attn.attn_mqa
    if getattr(layer, "tp_q_head_num", None) != HEADS:
        return _decline("attention layer heads")
    x = take_mxfp8_input(hidden_states, attn.fused_qkv_a_proj_with_mqa)
    if not (
        isinstance(x, Mxfp8SwizzledInput)
        and x.data.dtype == torch.float8_e4m3fn
        and tuple(x.data.shape) == (rows, HIDDEN)
        and x.data.is_contiguous()
        and x.scales.element_size() == 1
        and x.scales.is_contiguous()
        and x.scales.numel() >= X_SCALE_BYTES
    ):
        return _decline("hidden not a 128x4-swizzled MXFP8 input")
    rotary_emb = attn.rotary_emb
    if not (
        positions.dtype == torch.int64
        and positions.dim() == 2
        and positions.shape[0] == 3
        and positions.shape[1] >= rows
        and positions.stride(1) == 1
    ):
        return _decline("positions not int64 [3, rows]")
    if not (
        getattr(attn, "loop_query_buffer", None) is None
        or backend.loop_padded_query_heads(forward_batch, layer) is None
    ):
        return _decline("head-padded query slot")
    if not dsa_loop.fused_h64_prep_applies(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        rows=rows,
        positions=positions,
        rotary_emb=rotary_emb,
    ):
        return _decline("not a fused 64-head decode slot")
    device = hidden_states.device
    w = dsa_loop._plain_row_write(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        rows=rows,
        nope_dim=KV_LORA,
        rope_dim=ROPE,
        device=device,
    )
    if w is None:
        return _decline("KV store not one plain e4m3 row scatter")
    kv = w.kv_buffer.view(w.kv_buffer.shape[0], -1)
    if kv.dtype != torch.uint8:
        kv = kv.view(torch.uint8)
    if not (
        kv.shape[-1] == KV_LORA + ROPE
        and kv.stride(-1) == 1
        and kv.stride(0) % 16 == 0
        and w.loc.dtype == torch.int64
        and w.loc.dim() == 1
        and w.loc.shape[0] >= rows
        and w.loc.is_contiguous()
    ):
        return _decline("KV rows / loc layout")
    # As stock's prep does on every call (only the device and dtype are read).
    rotary_emb._match_cos_sin_cache_dtype(attn.q_a_layernorm.weight)
    cos_sin = rotary_emb.cos_sin_cache
    if not (
        cos_sin.dtype == torch.bfloat16
        and cos_sin.dim() == 2
        and cos_sin.shape[-1] == ROPE
        and cos_sin.is_contiguous()
        and cos_sin.device == device
    ):
        return _decline("cos_sin_cache not bf16 [P, 64]")
    weights = _layer_weights.get(id(attn))
    if weights is None:
        return _decline("slot not set up at load")
    if device not in _workspace and torch.cuda.is_current_stream_capturing():
        return _decline("first seen while capturing")
    ws, qkv_scratch = _buffers(device)

    prep = build_prep(
        attn,
        x,
        positions,
        w.loc[:rows],
        kv,
        w.reserved_skip_index,
        weights,
        (ws, qkv_scratch),
        write=w,
    )
    if mode() == 2 and not torch.cuda.is_current_stream_capturing():
        _selftest(attn, hidden_states, positions, prep)
    global engaged_calls
    engaged_calls += 1
    _note(f"{rows} rows, {'verify' if fm.is_target_verify() else 'decode'}")
    return prep


def _selftest(attn, hidden_states, positions, prep: DepFrontPrep) -> None:
    """Mode 2: the front against stock's kernels on this call's inputs, into scratch KV
    rows (one log line per slot and row count)."""
    rows = hidden_states.shape[0]
    key = (id(attn), rows)
    if key in _selftested:
        return
    _selftested.add(key)
    try:
        from sglang.kernels.ops.attention.set_mla_kv_concat_q import (
            set_mla_kv_concat_q_fp8,
        )
        from sglang.kernels.ops.attention import glm54_front_qb_sm100 as fq

        dev = hidden_states.device
        qkv = attn.fused_qkv_a_proj_with_mqa(hidden_states)[0]
        q, latent = qkv.split([Q_LORA, KV_LORA + ROPE], dim=-1)
        k_nope, k_pe = latent[..., :KV_LORA], latent[..., KV_LORA:]
        q, k_nope = attn._qk_a_norm(q, k_nope)
        qb = attn.q_b_proj_forward(q)
        q_nope, q_pe = qb.split([NOPE, ROPE], dim=-1)
        q_nope_out = torch.bmm(q_nope.transpose(0, 1), attn.w_kc).transpose(0, 1)
        loc = torch.arange(rows, dtype=torch.int64, device=dev)
        kv_ref = torch.zeros((rows, KV_LORA + ROPE), dtype=torch.uint8, device=dev)
        q_ref = torch.empty_like(prep.q)
        set_mla_kv_concat_q_fp8(
            kv_ref,
            loc,
            k_nope.contiguous(),
            k_pe.contiguous(),
            q_nope_out.contiguous(),
            q_pe.contiguous(),
            mrope=(attn.rotary_emb, positions),
            skip_loc=-1,
            q_out=q_ref,
        )
        kv_new = torch.zeros_like(kv_ref)
        q_new = torch.empty_like(prep.q)
        args = list(prep._args)
        args[13], args[14], args[15] = loc, kv_new, q_new
        # The reference stores every row (skip_loc -1): so does the front here.
        fq.glm54_front_full(*args, **{**prep._kw, "skip_loc": -1})
        torch.cuda.synchronize(dev)
        qe = (q_new.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean().item()
        ke = (kv_new == kv_ref).float().mean().item()
        qd = (
            (q_new.float() - q_ref.float()).abs().max().item()
            if qe < 1.0
            else 0.0
        )
        logger.info(
            "GLM-5.4 DEP front selftest layer %d rows %d: q bytes equal %.5f "
            "(max |diff| %.4g), KV bytes equal %.5f",
            attn.layer_id,
            rows,
            qe,
            qd,
            ke,
        )
    except Exception as e:  # a diagnostic only
        logger.warning("GLM-5.4 DEP front selftest failed: %r", e)
