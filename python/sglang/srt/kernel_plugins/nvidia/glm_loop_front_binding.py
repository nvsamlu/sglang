"""Binding of sgl-nvidia-mega's GLM-5.4 front unit into GLM LoopLM's split decode.

The front unit (``sgl_nvidia_mega.glm5_4.sm103.attention.front.Front``) is one kernel
for a decode slot's query side, from the hop's MXFP8 hidden through the KV row write:
qkv_a, the q_a / kv_a RMSNorms (q_a with stock's MXFP8 rounding), q_b, the W_UK absorb,
MRoPE on q_pe / k_pe and the e4m3 KV row store. ``SGLANG_GLM54_MEGA_FRONT=1`` selects
it; 0 (default) keeps stock.

``forward_absorb_prepare`` calls ``prepare`` first on every q_lora slot. It serves
captured decode / target-verify steps of the target model at 8 or 16 query heads per
rank, 1-8 rows, on the slots whose indexer does not run, where stock would run the
split-K decode prep on the raw 576 B FP8 KV rows; any other call returns None before
launching anything and runs stock. On success it returns ``(q_nope_out, q_pe)``:
``[rows, heads, 512]`` absorbed q_nope and ``[rows, heads, 64]`` rotated q_pe, with the
KV rows already written (the caller marks ``_kv_cache_saved_early``).

The packed weights (about 31 MB per physical layer), the compiled kernel and the
shared scratch are made outside stream capture (CUDA-graph warmup runs); a slot first
seen while capturing runs stock. The kernel is a 152-CTA grid whose CTAs spin on each
other: it needs every SM of the device.

``SGLANG_GLM54_MEGA_FRONT=2`` (tpmk-2 M1) serves the same hook with the persistent
Lamport + tcgen05 front ``sgl_nvidia_mega.glm5_4.sm103.persist.front_tc.FrontTc``: 4 or 8
query heads per rank (TP16 / TP8), 1-16 rows, bit-identical to the stock chain
(mxfp8_small_m qkv_a, dual_rmsnorm_mxfp8_g32, FlashInfer warp-split-K q_b, bf16_bmm_small_m
with the decode prep). Grid 144 (36 clusters of 4, 1 CTA/SM, ~188 KB smem), PDL-early
behind the hop. With ``SGLANG_TPMK_FRONT_DRAFT=1`` it also serves the NextN layer's
non-indexer slots (rows <= 8; #62549's draft attention front).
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
MAX_ROWS = 8
HEADS = (8, 16)
# FlashInfer's 128x4 swizzled ue8m0 scales of a [<=128, HIDDEN] activation.
X_SCALE_BYTES = 128 * (HIDDEN // 32)

_front: Any = None
_kernels: Dict[Tuple[Any, int, float], Any] = {}
_blobs: Dict[Tuple[Any, int, int, int], torch.Tensor] = {}
_scratch: Dict[Tuple[Any, int], Tuple[torch.Tensor, ...]] = {}
_noted = set()
# Launches since the last reset (the glm54_mega switch resets it around a recapture).
engaged_calls = 0
# Mode 2 (tpmk-2): per (device, heads) runner + output scratch, per-layer packed blobs.
TPMK_HEADS = (4, 8)
TPMK_MAX_ROWS = 16
TPMK_MAX_ROWS_DRAFT = 8
_tpmk_ft: Any = None
_tpmk_state: Dict[Tuple[Any, int], Tuple[Any, torch.Tensor, torch.Tensor]] = {}
_tpmk_blobs: Dict[Tuple[Any, int, int, int], Tuple[torch.Tensor, ...]] = {}


def mode() -> int:
    return int(envs.SGLANG_GLM54_MEGA_FRONT.get() or 0)


def _front_module():
    global _front
    if _front is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.attention import front

            _front = front
        except ImportError as e:
            logger.warning(
                "SGLANG_GLM54_MEGA_FRONT is set but sgl_nvidia_mega.glm5_4 is not "
                "importable (%s): GLM-5.4 decode query prep stays stock.",
                e,
            )
            _front = False
    return _front or None


def _tpmk_module():
    global _tpmk_ft
    if _tpmk_ft is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.persist import front_tc

            _tpmk_ft = front_tc
        except ImportError as e:
            logger.warning(
                "SGLANG_GLM54_MEGA_FRONT=2 but sgl_nvidia_mega.glm5_4.sm103.persist.front_tc "
                "is not importable (%s): GLM-5.4 decode query prep stays stock.",
                e,
            )
            _tpmk_ft = False
    return _tpmk_ft or None


def _tpmk_runner(ft, device, heads: int, tok: int):
    """(FrontRunner, q_out [16, heads, 512], q_pe [16, heads, 64]) of this device, with the
    ``tok`` kernel compiled; None while capturing if anything is missing."""
    key = (device, heads)
    st = _tpmk_state.get(key)
    if st is None:
        if _capturing():
            return None
        bf = torch.bfloat16
        st = (
            ft.FrontRunner(device, heads),
            torch.zeros((ft.TOKMAX, heads, KV_LORA), dtype=bf, device=device),
            torch.zeros((ft.TOKMAX, heads, ROPE), dtype=bf, device=device),
        )
        _tpmk_state[key] = st
    if (tok, False) not in st[0]._k:
        if _capturing():
            return None
        st[0].kernel(tok, False)
    return st


def _tpmk_blob(ft, attn):
    qkv_a, q_b, w_kc = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj, attn.w_kc
    key = (
        w_kc.device,
        qkv_a.weight.data_ptr(),
        q_b.weight.data_ptr(),
        w_kc.data_ptr(),
    )
    blob = _tpmk_blobs.get(key)
    if blob is None:
        if _capturing():
            return None
        from flashinfer import block_scale_interleave

        s1_sw = block_scale_interleave(
            qkv_a.weight_scale_inv.view(torch.uint8).contiguous()
        ).contiguous()
        blob = ft.FrontRunner.pack(
            qkv_a.weight.view(torch.uint8),
            s1_sw,
            q_b.weight.view(torch.uint8),
            q_b.weight_scale_inv.view(torch.uint8),
            w_kc.contiguous(),
        )
        _tpmk_blobs[key] = blob
        if len(_tpmk_blobs) % 16 == 1:
            logger.info(
                "tpmk-2 front: %d layer weight blobs packed (%.2f GB)",
                len(_tpmk_blobs),
                sum(b.numel() for t in _tpmk_blobs.values() for b in t) / 2**30,
            )
    return blob


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _in_capture_mode() -> bool:
    from sglang.srt.model_executor.runner import get_is_capture_mode

    return bool(get_is_capture_mode())


def _note(what: str) -> None:
    if what not in _noted:
        _noted.add(what)
        logger.info("GLM-5.4 mega front unit engaged: %s", what)


def _decline(why: str) -> None:
    key = "decline:" + why
    if key not in _noted:
        _noted.add(key)
        logger.info("GLM-5.4 mega front unit declined a slot (stock runs): %s", why)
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
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        return False
    w = getattr(linear, "weight", None)
    s = getattr(linear, "weight_scale_inv", None)
    return (
        w is not None
        and s is not None
        # The trtllm MXFP8 backend shuffles the weight in place.
        and getattr(linear, "weight_scale_inv_shuffled", None) is None
        and w.dtype == torch.float8_e4m3fn
        and tuple(w.shape) == (n, k)
        and w.is_contiguous()
        and s.element_size() == 1
        and tuple(s.shape) == (n, k // 32)
        and s.is_contiguous()
    )


def _sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _kernel(front, device, heads: int, eps: float):
    key = (device, heads, eps)
    kern = _kernels.get(key)
    if kern is None:
        if _capturing():
            return None
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass import Int32, Int64

        z, one = Int64(0), Int32(1)
        kern = cute.compile(
            front.Front(heads=heads, max_rows=MAX_ROWS, eps=eps),
            *([z] * 9),
            one,
            z,
            z,
            one,
            z,
            z,
            z,
            one,
            z,
            z,
            z,
            cuda.CUstream(0),
        )
        _kernels[key] = kern
    return kern


def _blob(front, attn, heads: int) -> Optional[torch.Tensor]:
    qkv_a, q_b, w_kc = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj, attn.w_kc
    key = (
        w_kc.device,
        qkv_a.weight.data_ptr(),
        q_b.weight.data_ptr(),
        w_kc.data_ptr(),
    )
    blob = _blobs.get(key)
    if blob is None:
        if _capturing():
            return None
        blob = front.pack_front_weights(
            qkv_a.weight.view(torch.uint8),
            qkv_a.weight_scale_inv.view(torch.uint8),
            q_b.weight.view(torch.uint8),
            q_b.weight_scale_inv.view(torch.uint8),
            w_kc,
        )
        _blobs[key] = blob
        if len(_blobs) % 16 == 1:
            logger.info(
                "GLM-5.4 mega front unit: %d layer weight blobs packed (%.2f GB)",
                len(_blobs),
                sum(b.numel() for b in _blobs.values()) / 2**30,
            )
    return blob


def _buffers(front, device, heads: int):
    key = (device, heads)
    bufs = _scratch.get(key)
    if bufs is None:
        if _capturing():
            return None
        bf = torch.bfloat16
        counter_words = max(
            int(getattr(front, "COUNTER_WORDS", 0)), int(front.N_COUNTERS)
        )
        bufs = (
            torch.zeros((MAX_ROWS, NA), dtype=bf, device=device),
            torch.zeros((MAX_ROWS, heads * QKH), dtype=bf, device=device),
            torch.zeros((MAX_ROWS, heads, KV_LORA), dtype=bf, device=device),
            torch.zeros((MAX_ROWS, heads, ROPE), dtype=bf, device=device),
            torch.zeros((counter_words,), dtype=torch.int32, device=device),
            torch.zeros((int(front.N_STAMPS),), dtype=torch.int64, device=device),
        )
        _scratch[key] = bufs
    return bufs


def _launch(kern, args) -> None:
    """``kern`` on the current stream: tensors pass as Int64 pointers, ``("i32" | "i64",
    value)`` as scalars."""
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Int64

    conv = []
    for a in args:
        if isinstance(a, tuple):
            conv.append(Int32(a[1]) if a[0] == "i32" else Int64(a[1]))
        else:
            conv.append(Int64(a.data_ptr()))
    # Taken at call time: a stream object kept from setup escapes graph capture.
    kern(*conv, cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def prepare(
    attn,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    prev_topk_indices: Optional[torch.Tensor],
    *,
    backend=None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(q_nope_out [rows, heads, 512], q_pe [rows, heads, 64])`` from the front unit,
    with this slot's KV rows written, or None for stock (nothing launched)."""
    m = mode()
    if m not in (1, 2):
        return None
    fm = forward_batch.forward_mode
    nextn = bool(getattr(attn, "is_nextn", False))
    if not (
        (fm.is_decode() or fm.is_target_verify())
        and _in_capture_mode()
        and (
            not nextn
            or (m == 2 and int(envs.SGLANG_TPMK_FRONT_DRAFT.get() or 0) == 1)
        )
        and not attn.should_run_indexer(prev_topk_indices)
    ):
        return None

    from sglang.srt.layers.attention.dsa import dsa_loop
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.quantization.mxfp8_input import (
        Mxfp8SwizzledInput,
        take_mxfp8_input,
    )
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    heads = attn.num_local_heads
    rows = hidden_states.shape[0]
    layer = attn.attn_mqa
    if heads not in (HEADS if m == 1 else TPMK_HEADS) or getattr(
        layer, "tp_q_head_num", None
    ) != heads:
        return _decline(f"{heads} heads per rank (mode {m})")
    max_rows = (
        MAX_ROWS if m == 1 else (TPMK_MAX_ROWS_DRAFT if nextn else TPMK_MAX_ROWS)
    )
    if not 1 <= rows <= max_rows:
        return None
    if not (
        attn.q_lora_rank == Q_LORA
        and attn.kv_lora_rank == KV_LORA
        and attn.qk_rope_head_dim == ROPE
        and attn.qk_nope_head_dim == NOPE
        and getattr(attn, "dcp_size", 1) == 1
        and not hasattr(attn, "q_a_proj")
        and not getattr(attn, "is_packed_weight", False)
        and getattr(attn, "fused_qkv_a_proj_with_mqa", None) is not None
    ):
        return _decline("attention shape or projection layout")
    if not getattr(attn, "q_a_norm_mxfp8", False):
        return _decline("q_b input not MXFP8 (q_a_norm_mxfp8 off)")
    if not (
        _mx_weight(attn.fused_qkv_a_proj_with_mqa, NA, HIDDEN)
        and _mx_weight(attn.q_b_proj, heads * QKH, Q_LORA)
        and attn.w_kc is not None
        and attn.w_kc.dtype == torch.bfloat16
        and tuple(attn.w_kc.shape) == (heads, NOPE, KV_LORA)
    ):
        return _decline("weights not plain row-major MXFP8 / bf16 W_UK")
    if not (
        _plain_norm(attn.q_a_layernorm, Q_LORA)
        and _plain_norm(attn.kv_a_layernorm, KV_LORA)
        and attn.q_a_layernorm.variance_epsilon == attn.kv_a_layernorm.variance_epsilon
    ):
        return _decline("q_a / kv_a norms")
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
        isinstance(rotary_emb, MRotaryEmbedding)
        and positions.dtype == torch.int64
        and positions.dim() == 2
        and positions.shape[0] == 3
        and positions.shape[1] >= rows
        and positions.stride(1) == 1
    ):
        return _decline("positions / rotary")
    if backend is None:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
    probe = torch.empty((rows, 1), dtype=torch.bfloat16, device="meta")
    if not (
        isinstance(backend, DeepseekSparseAttnBackend)
        and getattr(backend, "kv_fp8_cast_on_write", False)
        and getattr(backend, "hisparse_coordinator", None) is None
        and (
            getattr(attn, "loop_query_buffer", None) is None
            or backend.loop_padded_query_heads(forward_batch, layer) is None
        )
        and dsa_loop.split_prep_applies(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            q_pe=probe,
            k_nope=probe,
            k_pe=probe,
            rotary_emb=rotary_emb,
            positions=positions,
        )
    ):
        return _decline("not a split-K decode prep slot")
    device = hidden_states.device
    front = _front_module() if m == 1 else _tpmk_module()
    if front is None:
        return None
    if _sm_count(device) < int(front.GRID):
        return _decline(f"{_sm_count(device)} SMs < grid {front.GRID}")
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
        kv.shape[-1] >= KV_LORA + ROPE
        and kv.stride(-1) == 1
        and w.loc.dtype == torch.int64
        and w.loc.dim() == 1
        and w.loc.shape[0] >= rows
        and w.loc.is_contiguous()
    ):
        return _decline("KV rows / loc layout")
    # As stock's decode prep does on every call (only the device and dtype are read).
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
    eps = float(attn.q_a_layernorm.variance_epsilon)
    if m == 2:
        return _run_tpmk(
            front, attn, x, rows, heads, eps, kv, w, positions, cos_sin, rotary_emb, fm,
            nextn,
        )
    kern = _kernel(front, device, heads, eps)
    blob = _blob(front, attn, heads)
    bufs = _buffers(front, device, heads)
    if kern is None or blob is None or bufs is None:
        return _decline("first seen while capturing")

    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    qa_out, qb_out, q_out, q_rope, counters, stamps = bufs
    skip = w.reserved_skip_index
    _launch(
        kern,
        [
            blob,
            x.data,
            x.scales,
            attn.q_a_layernorm.weight,
            qa_out,
            qb_out,
            q_out,
            counters,
            stamps,
            ("i32", rows),
            attn.kv_a_layernorm.weight,
            kv,
            ("i32", kv.stride(0) * kv.element_size()),
            w.loc,
            ("i64", -1 if skip is None else int(skip)),
            positions,
            ("i32", positions.stride(0)),
            cos_sin,
            ("i64", _mrope_axis_bits(rotary_emb)),
            q_rope,
        ],
    )
    global engaged_calls
    engaged_calls += 1
    _note(f"{heads} heads, {'verify' if fm.is_target_verify() else 'decode'}")
    return q_out[:rows], q_rope[:rows]


def _run_tpmk(front, attn, x, rows, heads, eps, kv, w, positions, cos_sin, rotary_emb, fm, nextn):
    """Mode 2: one FrontTc launch on the current stream; returns views of the shared
    output scratch (consumed by this slot's attention before the next front writes)."""
    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    device = x.data.device
    tok = 8 if rows <= 8 else 16
    st = _tpmk_runner(front, device, heads, tok)
    blob = _tpmk_blob(front, attn)
    if st is None or blob is None:
        return _decline("first seen while capturing (mode 2)")
    runner, q_out, q_pe = st
    skip = w.reserved_skip_index
    runner.run(
        blob,
        x.data,
        x.scales,
        rows,
        attn.q_a_layernorm.weight,
        attn.kv_a_layernorm.weight,
        eps,
        eps,
        kv,
        kv.stride(0) * kv.element_size(),
        w.loc,
        -1 if skip is None else int(skip),
        positions,
        cos_sin,
        _mrope_axis_bits(rotary_emb),
        q_out[:rows],
        q_pe[:rows],
        stream=torch.cuda.current_stream().cuda_stream,
    )
    global engaged_calls
    engaged_calls += 1
    _note(
        f"tpmk-2 front_tc: {heads} heads, tok {tok}, "
        f"{'draft ' if nextn else ''}{'verify' if fm.is_target_verify() else 'decode'}"
    )
    return q_out[:rows], q_pe[:rows]
