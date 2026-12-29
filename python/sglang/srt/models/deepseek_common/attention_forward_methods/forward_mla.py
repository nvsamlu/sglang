from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.attention.mla_qk_prep import absorbed_bmm_concat_cast_q_fp8
from sglang.kernels.ops.gemm import pfk5_glue
from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
    bf16_bmm_small_m,
    bf16_bmm_small_m_mxfp8,
    can_use_bf16_bmm_small_m,
    can_use_bf16_bmm_small_m_mxfp8,
)
from sglang.kernels.ops.layernorm.norm import (
    can_use_dual_rmsnorm,
    can_use_dual_rmsnorm_mxfp8_g32,
    can_use_rmsnorm_g128,
    can_use_rmsnorm_mxfp8_g32,
    fused_dual_rmsnorm,
    fused_dual_rmsnorm_mxfp8_g32,
    rmsnorm_g128,
    rmsnorm_mxfp8_g32,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    per_tensor_quant_mla_fp8,
    per_token_group_quant_mla_deep_gemm_masked_fp8,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.utils import is_graph_dsa_split_op_surface
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    prepare_kv_for_attention,
    uses_raw_fp8_dsa_kv_layout,
)
from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
from sglang.srt.layers.cp.interleave import (
    DSAInterleaveCPIndexerOverlap,
    is_interleave_extend,
)
from sglang.srt.layers.dcp import (
    all_gather_kv_cache_for_mla_extend,
    all_gather_q_for_mla_decode,
    cp_lse_ag_out_rs_mla,
    dcp_a2a_lse_reduce,
    dcp_push_combine_fits,
    dcp_push_combine_reduce,
    is_dsa_dcp_gathered_prefill,
)
from sglang.srt.layers.dcp.layout import (
    dsa_shards_index_k,
    is_mla_dcp_lse_base_on_e,
)
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.layers.quantization.fp8_utils import attach_g128_input
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.lora.utils import kv_b_lora_correction
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_common.utils import (
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS,
    _is_cpu,
    _is_cublas_ge_129,
    _is_cuda,
    _is_gfx95_supported,
    _is_hip,
    _is_musa,
    _is_sail,
    _is_xpu,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import BumpAllocator

logger = logging.getLogger(__name__)
_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()
# SGLANG_GLM_LOOP_QB_NORM_FOLD=auto: the largest row count per attention head count (heads per rank) at which the fold
# runs. GB300 layer chain (qkv_a -> norm -> q_b -> W_UK + prep, real GLM-5.4 weights, push reduce on both sides,
# 5 fresh graph captures): H4 R6 -1.03 us; H8 R4 -1.29, R8 -0.58, R12 -0.16 (tpmk ND8).
_QB_NORM_FOLD_AUTO_MAX_ROWS = {4: 16, 8: 8}
_ENABLE_DSA_Q8KV8_BORN_FP8_Q = envs.SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q.get()
_ENABLE_DSA_Q8KV8_QPREP_OVERLAP = envs.SGLANG_ENABLE_DSA_Q8KV8_QPREP_OVERLAP.get()
# SGLANG_IDXTP_ABSORB_UNDER_INDEXER: indexer-layer calls captured with q_b_proj + the query / KV prep on alt_stream
# (reset and logged by the absorb_under_indexer set_internal_state key).
# (mode 1) of those, the calls whose alt_stream also waited for the indexer's logits.
absorb_under_indexer_engaged_calls = 0
absorb_under_indexer_after_logits_calls = 0


def _count_absorb_under_indexer(after_logits: bool) -> None:
    global absorb_under_indexer_engaged_calls, absorb_under_indexer_after_logits_calls
    absorb_under_indexer_engaged_calls += 1
    absorb_under_indexer_after_logits_calls += int(after_logits)

from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA


def is_kv_b_lora_active(attn_module: DeepseekV2AttentionMLA) -> bool:
    return getattr(getattr(attn_module, "kv_b_proj", None), "set_lora", False)


@dataclass(frozen=True)
class MlaBmmFusionPlan:
    q_nope_t: torch.Tensor
    q_nope_out_buf: torch.Tensor
    q_nope_out_view: torch.Tensor
    attn_output_buf: torch.Tensor


class MlaQLatent(NamedTuple):
    """Q and latent KV of a q_lora_rank=None layer; the absorb fields stay None
    unless the prepare step already split and absorbed q."""

    q: torch.Tensor
    latent_cache: torch.Tensor
    k_nope: torch.Tensor
    topk_indices: Optional[torch.Tensor]
    q_nope: Optional[torch.Tensor] = None
    q_pe: Optional[torch.Tensor] = None
    k_pe: Optional[torch.Tensor] = None
    q_nope_out: Optional[torch.Tensor] = None
    fusion_plan: Optional[MlaBmmFusionPlan] = None


def _select_local_dcp_heads_for_autotune(
    attn_output: torch.Tensor, num_local_heads: int
) -> torch.Tensor:
    """Select this rank's head shard without communicating dummy outputs."""
    rank = get_parallel().attn_dcp_rank
    return attn_output.narrow(1, rank * num_local_heads, num_local_heads)


@eager_on_graph(True)
def bcg_dcp_extend_kv_gather(
    token_to_kv_pool,
    attn_mqa,
    forward_batch: ForwardBatch,
    kv_lora_rank: int,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
) -> None:
    """Assemble the DCP extend KV buffer; an eager break under breakable graphs.
    Under a prefill graph, read the live batch: replay re-supplies the capture-time arg."""
    if is_in_prefill_graph_scope():
        forward_batch = get_forward_batch()
    metadata = forward_batch.attn_dcp_metadata
    if metadata.dcp_kv_buffer is None:
        shape = token_to_kv_pool.get_kv_buffer_shape()[0]
        metadata.dcp_kv_buffer = torch.empty(
            (forward_batch.seq_lens_sum, *shape[1:]),
            dtype=token_to_kv_pool.dtype,
            device=k_nope.device,
        )
    if metadata.dcp_extend_prefix_lens_sum == 0:
        # No prefix KV on any DCP rank: skip the collective. The buffer holds the
        # real tokens; a replayed k_nope/k_pe is padded to the bucket.
        num_tokens = metadata.dcp_kv_buffer.shape[0]
        metadata.dcp_kv_buffer[..., :kv_lora_rank] = k_nope[:num_tokens]
        metadata.dcp_kv_buffer[..., kv_lora_rank:] = k_pe[:num_tokens]
        return
    all_gather_kv_cache_for_mla_extend(
        token_to_kv_pool,
        attn_mqa,
        forward_batch.extend_prefix_lens_cpu,
        metadata.dcp_local_prefix_kv_indices,
        metadata.dcp_extend_prefix_lens_sum,
        metadata.dcp_kv_buffer,
        kv_lora_rank,
        k_nope,
        k_pe,
    )


if _is_cuda:
    from sglang.kernels.ops.gemm import bmm_fp8


def _megakernel_qkv_latent(
    module: DeepseekV2AttentionMLA,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> Optional[torch.Tensor]:
    """A covered megakernel step's [q_lora | kv_lora + rope] latent of every row of the
    attention, in place of the stock projection and its attention-TP gather."""
    slots = get_forward().megakernel_slots
    if slots is None or slots.mla_qkv_latent is None:
        return None
    return slots.mla_qkv_latent(module, hidden_states, forward_batch)


def _megakernel_qk_norms(
    module: DeepseekV2AttentionMLA, q: torch.Tensor, k_nope: torch.Tensor
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """A covered megakernel step's q_a / kv_a RMSNorm outputs of the latent's q and
    k_nope, when its projection produced them, in place of the stock norms."""
    slots = get_forward().megakernel_slots
    if slots is None or slots.mla_qk_norms is None:
        return None
    return slots.mla_qk_norms(module, q, k_nope)


def _megakernel_query_kv_write(
    module: DeepseekV2AttentionMLA,
    *,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    llama_4_scaling: Optional[torch.Tensor],
    cp_overlap: bool,
) -> Optional[torch.Tensor]:
    """The merged FP8 query of a covered megakernel step's fused W_UK absorb, RoPE,
    quantize and KV row write, or None where the stock q or KV write would differ."""
    slots = get_forward().megakernel_slots
    if slots is None or slots.mla_query_kv_write is None:
        return None
    kv = get_attn_backend().kv_layers.layer(module.attn_mqa.layer_id)
    # The stock rows: a plain pool's own MLA door writes the layer's key buffer at loc.
    if not (
        module.w_kc.dtype == torch.bfloat16
        and not module.use_deep_gemm_bmm
        and kv_b_lora_correction(module) is None
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and module._fuse_rope_for_trtllm_mla(forward_batch)
        and not cp_overlap
        and module.dcp_size == 1
        and get_parallel().attn_dcp_size == 1
        and llama_4_scaling is None
        and kv.plain
        and kv.view.supports_external_mla_kv_write
    ):
        return None
    return slots.mla_query_kv_write(
        layer=module.attn_mqa,
        q_nope=q_nope,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        positions=forward_batch.positions,
        cos_sin_cache=module.rotary_emb.cos_sin_cache,
        w_kc=module.w_kc,
        kv_rows=kv.view.get_key_buffer(kv.view_layer_id),
        loc=KVWriteLoc.for_batch(forward_batch).loc,
    )


def _apply_attention_output_gate(module, attn_output, gate):
    apply_gate = getattr(module, "apply_attention_output_gate", None)
    if apply_gate is not None:
        return apply_gate(attn_output, gate)
    if hasattr(module, "_apply_gated"):
        return module._apply_gated(attn_output, gate)
    raise RuntimeError(
        "Prepared MLA attention gates are unsigmoided and require a "
        "model-specific application hook"
    )


def _megakernel_output_projection(
    module: DeepseekV2AttentionMLA, x: torch.Tensor
) -> Optional[torch.Tensor]:
    """A covered megakernel step's o_proj output, where o_proj leaves its
    attention-TP sum to the layer boundary."""
    slots = get_forward().megakernel_slots
    if slots is None or slots.attention_output_projection is None:
        return None
    o_proj = module.o_proj
    # A LoRA wrapper adds its delta, and CP decode attention TP all-reduces in o_proj.
    if not (
        isinstance(o_proj, RowParallelLinear)
        and not o_proj.reduce_results
        and not o_proj.use_decode_attn_tp
    ):
        return None
    return slots.attention_output_projection(module, x)


def _mega_front_prepare(
    module,
    hidden_states,
    positions,
    forward_batch,
    prev_topk_indices,
    *,
    stock_query_path: bool,
):
    """SGLANG_GLM54_MEGA_FRONT=1|2: ``(q_nope_out, q_pe)`` from sgl-nvidia-mega's front
    unit for a captured GLM-5.4 decode slot whose indexer does not run, with its KV
    rows written; None runs stock. ``stock_query_path``: no other query path of
    forward_absorb_prepare (fused bmm, replicated Q, CP overlap, llama-4 scaling, an
    output gate, trtllm-fused RoPE) would take this call."""
    if envs.SGLANG_GLM54_MEGA_FRONT.get() not in (1, 2):
        return None
    if not (
        stock_query_path
        and module.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and module.rotary_emb is not None
        and not module.needs_unfused_mla_qkv
        and not module.use_deep_gemm_bmm
        and not is_batch_invariant_mode_enabled()
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and kv_b_lora_correction(module) is None
        and not getattr(module, "_kimi_split_gguf_kv_b", False)
        and not module.is_dcp_q_replicate_phase(forward_batch)
        and get_forward().megakernel_slots is None
    ):
        return None
    from sglang.srt.kernel_plugins.nvidia import glm_loop_front_binding

    return glm_loop_front_binding.prepare(
        module,
        hidden_states,
        positions,
        forward_batch,
        prev_topk_indices,
        backend=get_attn_backend(),
    )


def _dep_front_prepare(
    module,
    hidden_states,
    positions,
    forward_batch,
    prev_topk_indices,
    *,
    stock_query_path: bool,
):
    """depk-3 SGLANG_GLM54_DEP_FRONT: a ``DepFrontPrep`` (kernel_plugins/nvidia/
    glm54_dep_front.py) for a captured 64-head GLM-5.4 slot whose indexer does not run;
    the fused 64-head decode launches it right before itself. None runs stock.
    ``stock_query_path`` as for ``_mega_front_prepare``."""
    if envs.SGLANG_GLM54_DEP_FRONT.get() < 1:
        return None
    if not (
        stock_query_path
        and getattr(module, "_dep_front_ready", False)
        and module.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and module.rotary_emb is not None
        and not module.needs_unfused_mla_qkv
        and not module.use_deep_gemm_bmm
        and not is_batch_invariant_mode_enabled()
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and kv_b_lora_correction(module) is None
        and not getattr(module, "_kimi_split_gguf_kv_b", False)
        and not module.is_dcp_q_replicate_phase(forward_batch)
        and get_forward().megakernel_slots is None
    ):
        return None
    from sglang.srt.kernel_plugins.nvidia import glm54_dep_front

    return glm54_dep_front.prepare(
        module,
        hidden_states,
        positions,
        forward_batch,
        prev_topk_indices,
        backend=get_attn_backend(),
    )


def _mega_back_fold_request(module, forward_batch, attention_output_gate) -> bool:
    """SGLANG_GLM54_MEGA_BACK=2: offer W_UV to sgl-nvidia-mega's back unit for this
    attention call when forward_absorb_core would itself turn the bf16 attention output
    into an MXFP8 o_proj input (bf16_bmm_small_m_mxfp8, captured steps). True when an
    offer was made: the caller then takes the result back with take_fold()."""
    if envs.SGLANG_GLM54_MEGA_BACK.get() != 2:
        return False
    from sglang.srt.layers.quantization.mxfp8_input import (
        accepts_mxfp8_swizzled_input,
    )
    from sglang.srt.model_executor.runner import get_is_capture_mode

    mode = forward_batch.forward_mode
    w_vc = getattr(module, "w_vc", None)
    if not (
        (mode.is_decode() or mode.is_target_verify())
        and get_is_capture_mode()
        and not is_batch_invariant_mode_enabled()
        and attention_output_gate is None
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and kv_b_lora_correction(module) is None
        and not getattr(module, "_kimi_split_gguf_kv_b", False)
        and not module.use_deep_gemm_bmm
        and not _is_musa
        and module.dcp_size == 1
        and not module.is_dcp_mla_decode_phase(forward_batch)
        and w_vc is not None
        and w_vc.dtype == torch.bfloat16
        and tuple(w_vc.shape) == (8, module.kv_lora_rank, 256)
        and accepts_mxfp8_swizzled_input(module.o_proj)
    ):
        return False
    from sglang.srt.kernel_plugins.nvidia import glm_loop_back_binding

    # w_vc is the transposed view of a [heads, 256, 512] weight: the back unit's vb_proj.
    glm_loop_back_binding.request_fold(w_vc.transpose(1, 2))
    return True


def _plmk2_back_claims(module, forward_batch, q_nope_out, attention_output_gate) -> bool:
    """SGLANG_PLMK2_BACK=1: whether plmk-2's fused back pair will take this call's W_UV + o_proj (then the
    mega back unit is not offered the W_UV fold)."""
    if not envs.SGLANG_PLMK2_BACK.get():
        return False
    from sglang.srt.kernel_plugins.nvidia import plmk2_back_binding

    return plmk2_back_binding.claims(
        module, forward_batch, int(q_nope_out.shape[0]), attention_output_gate
    )


def _absorb_output_tail(module, output, topk_indices):
    """_finish_absorb_output's return for an o_proj output produced elsewhere."""
    if module.loop_return_topk:
        return output, topk_indices
    if module.next_skip_topk is None:
        return output
    return output, topk_indices if module.next_skip_topk else None


def _pfk5_born_q_applies(
    module,
    forward_batch,
    *,
    q_nope,
    q_pe,
    cp_overlap,
    kv_b_lora,
    llama_4_scaling,
    fuse_rope_for_trtllm_mla,
) -> bool:
    """pfk-5 R1 (SGLANG_PFK5_GLUE & 1): the CP interleave prefill's plain W_UK bmm path, whose
    backend (raw-fp8 DSA KV: trtllm / prims_ts) takes a merged e4m3 query when q_rope is None."""
    return bool(
        pfk5_glue.glue_mask() & 1
        and cp_overlap is not None
        and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        and module.use_dsa
        and module.rotary_emb is not None
        and not fuse_rope_for_trtllm_mla
        and not module.needs_unfused_mla_qkv
        and not module._kv_cache_saved_early
        and not module._q8kv8_qprep_overlap_pending
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and kv_b_lora is None
        and llama_4_scaling is None
        and module.dcp_size == 1
        and not module.use_deep_gemm_bmm
        and module.kv_lora_rank + module.qk_rope_head_dim == 576
        and getattr(get_attn_backend(), "kv_cache_dtype", None) == torch.float8_e4m3fn
        and uses_raw_fp8_dsa_kv_layout(
            getattr(get_attn_backend(), "dsa_prefill_impl", None)
        )
        and not is_batch_invariant_mode_enabled()
        and pfk5_glue.wuk_born_q_supported(q_nope, module.w_kc, q_pe)
    )


def _pfk5_fold_rope(module, q_nope, q_pe):
    """pfk-5 R1 v3 (value bit 3): the q rope half goes straight from the mrope kernel into the merged e4m3 query."""
    return (
        pfk5_glue.glue_value() & 8
        and isinstance(module.rotary_emb, MRotaryEmbedding)
        and pfk5_glue.wuk_cute_supported(q_nope, module.w_kc, q_pe)
    )


def _pfk5_finish_born_q(module, q_nope, q_pe, k_nope, k_pe, prefilled=None, positions=None):
    """Build the merged e4m3 query [T, H, kv_lora_rank + rope] from q_nope (pre-absorb) and the
    rotated q_pe. The backend's merged-query contract wants fp8 K whenever it stores KV; any
    other K (or a q_pe the kernel cannot take) gets the stock bf16 W_UK output.
    prefilled: the merged buffer whose rope half the mrope kernel already wrote (q_pe is then the
    unrotated input, rotated here only on the stock fallback)."""
    k_fp8 = (
        k_nope is not None
        and k_pe is not None
        and k_nope.dtype == torch.float8_e4m3fn
        and k_pe.dtype == torch.float8_e4m3fn
    )
    stores_kv = module.save_kv_cache and not module._kv_cache_saved_early
    if (stores_kv and not k_fp8) or not pfk5_glue.wuk_born_q_supported(
        q_nope, module.w_kc, q_pe
    ):
        pfk5_glue.CALLS["r1_fallback"] += 1
        if prefilled is not None:
            # Stock rotation of the unrotated q_pe (the key here is a throwaway copy).
            q_pe = module.rotary_emb(positions, q_pe, q_pe[:, :1].clone())[0]
        return torch.bmm(q_nope.transpose(0, 1), module.w_kc).transpose(0, 1), q_pe
    if prefilled is not None:
        pfk5_glue.CALLS["r1_cute_fold"] += 1
        return (
            pfk5_glue.wuk_born_q_fp8_cute(q_nope, module.w_kc, q_pe, out=prefilled, rope_done=True),
            None,
        )
    if pfk5_glue.glue_value() & 8 and pfk5_glue.wuk_cute_supported(q_nope, module.w_kc, q_pe):
        pfk5_glue.CALLS["r1_cute"] += 1
        return pfk5_glue.wuk_born_q_fp8_cute(q_nope, module.w_kc, q_pe), None
    pfk5_glue.CALLS["r1"] += 1
    return pfk5_glue.wuk_born_q_fp8_tma(q_nope, module.w_kc, q_pe), None


def _finish_absorb_output(module, attn_bmm_output, attention_output_gate, topk_indices):
    if attention_output_gate is not None:
        attn_bmm_output = _apply_attention_output_gate(
            module, attn_bmm_output, attention_output_gate
        )
    push = getattr(module, "o_proj_push", None)
    if push is not None and (
        (
            isinstance(attn_bmm_output, torch.Tensor)
            and attn_bmm_output.dtype == torch.bfloat16
        )
        or isinstance(attn_bmm_output, Mxfp8SwizzledInput)
    ):
        module.o_proj_push = None
        output = push(attn_bmm_output)
    else:
        output = _megakernel_output_projection(module, attn_bmm_output)
        if output is None:
            output, _ = module.o_proj(attn_bmm_output)
    if module.loop_return_topk:
        return output, topk_indices
    if module.next_skip_topk is None:
        return output
    return output, topk_indices if module.next_skip_topk else None


class DeepseekMLAForwardMixin:
    # Set by subclasses whose prepare_mla_qkv needs the absorbed query
    # materialized: disables deferred BMM fusion and born-FP8 query packing.
    # Applies only to this mixin's absorbed path, not MLA_ROCM.
    needs_unfused_mla_qkv = False
    # DSA decode capture: run q_b_proj, the absorbed q and the KV write on
    # alt_stream under the indexer instead of only q_b_proj before it.
    dsa_decode_absorb_under_indexer = False
    save_kv_cache: bool = True
    _kv_cache_saved_early = False
    # Apply W_UV to the DCP decode partials before the reduce (DSA layers only)
    dcp_v_preproject = False
    _dcp_v_weights: Optional[torch.Tensor] = None
    # Deferred BMM+attention fusion for q_lora_rank=None layers; only these
    # prepare through prepare_q_latent_and_absorb_without_q_lora.
    fuse_bmm_without_q_lora = False

    # Above this many rows the q-LoRA norm also writes the FP8 quant (enable_q_a_norm_fp8).
    q_a_norm_fp8_min_rows: Optional[int] = None
    q_a_norm_mxfp8: bool = False
    _skip_q_bf16_out: bool = False
    # SGLANG_GLM_LOOP_QB_NORM_FOLD: (kv_a norm weight, eps) while this call's k_nope is the raw kv_a and the W_UK +
    # decode-prep launch still has to apply its RMSNorm (forward_absorb_prepare).
    _k_norm_pending: Optional[tuple[torch.Tensor, float]] = None

    def enable_q_a_norm_fp8(self, min_rows: int) -> bool:
        """Let q_a_layernorm write DeepGEMM's 1x128 FP8 of its output for the q-LoRA
        projections above ``min_rows``; call once their weight scales are packed."""
        norm = getattr(self, "q_a_layernorm", None)
        scale = getattr(getattr(self, "q_b_proj", None), "weight_scale_inv", None)
        if (
            type(norm) is RMSNorm
            and not norm.cast_x_before_out_mul
            and norm.variance_size_override is None
            and can_use_rmsnorm_g128(norm.weight.shape[0], norm.weight.dtype)
            and scale is not None
            and scale.dtype == torch.int32
        ):
            self.q_a_norm_fp8_min_rows = min_rows
        return self.q_a_norm_fp8_min_rows is not None

    def enable_q_a_norm_mxfp8(self) -> bool:
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )

        norm = getattr(self, "q_a_layernorm", None)
        q_b = getattr(self, "q_b_proj", None)
        if (
            type(norm) is RMSNorm
            and not norm.cast_x_before_out_mul
            and norm.variance_size_override is None
            and can_use_rmsnorm_mxfp8_g32(norm.weight.shape[0], norm.weight.dtype)
            and accepts_mxfp8_swizzled_input(q_b)
        ):
            self.q_a_norm_mxfp8 = True
        return self.q_a_norm_mxfp8

    def _can_skip_q_bf16_out(self) -> bool:
        return (
            self._skip_q_bf16_out
            and self.skip_topk
            and not self.is_nextn
            and self.dcp_size == 1
            and getattr(self, "q_b_proj_qrep", None) is None
            and getattr(self, "q_b_proj_qrep_weight", None) is None
            and not getattr(self, "_use_min_latency_q_b_gemm", False)
            and not torch.compiler.is_compiling()
        )

    def _qb_norm_fold_config(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        forward_batch: ForwardBatch,
        cp_overlap,
    ) -> Optional[tuple[int, int, int]]:
        """SGLANG_GLM_LOOP_QB_NORM_FOLD: the fold kernel's (tok, stages, split_k) when this call may drop
        fused_dual_rmsnorm_mxfp8_g32: a captured GLM LoopLM decode / verify graph at attention TP (4 or 8 heads per
        rank, <= 16 rows) on a shared layer (no bf16 q consumer), whose only k_nope consumer is the fused W_UK +
        decode-prep launch (no CP, mega slot, born-FP8 q, LoRA or H64 path). Else None: the stock norms."""
        mode = (envs.SGLANG_GLM_LOOP_QB_NORM_FOLD.get() or "0").strip().lower()
        if mode in ("0", "false", "off", "no"):
            return None
        if mode == "auto" and q.shape[0] > _QB_NORM_FOLD_AUTO_MAX_ROWS.get(
            self.num_local_heads, 0
        ):
            return None
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if not (
            self.q_a_norm_mxfp8
            and get_is_capture_mode()
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and self._can_skip_q_bf16_out()
            and (
                self.num_local_heads == 8
                or (
                    self.num_local_heads == 4
                    and envs.SGLANG_GLM_LOOP_H4_COVERAGE.get()
                )
            )
            and 0 < q.shape[0] <= 16
            and q.shape[0] == k_nope.shape[0]
            and cp_overlap is None
            and not self.dsa_decode_absorb_under_indexer
            and self.rotary_emb is not None
            and not self.needs_unfused_mla_qkv
            and not self.use_deep_gemm_bmm
            and self.w_kc.dtype == torch.bfloat16
            and not _ENABLE_DSA_Q8KV8_BORN_FP8_Q
            and not _SGLANG_EXPERIMENTAL_LORA_OPTI
            and kv_b_lora_correction(self) is None
            and not getattr(self, "_kimi_split_gguf_kv_b", False)
            and get_forward().megakernel_slots is None
            and envs.SGLANG_ENABLE_GLM_LOOP_DECODE_PREP.get()
        ):
            return None
        q_b = self.q_b_proj
        if (
            getattr(q_b, "bias", None) is not None
            or getattr(q_b, "weight_scale_inv_swizzled", None) is None
        ):
            return None
        from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_rmsnorm_sm100 import can_use

        return can_use(q, self.q_a_layernorm.weight, q_b.weight)

    def _flush_k_norm(self, k_nope: torch.Tensor) -> torch.Tensor:
        """The kv_a RMSNorm of a raw k_nope the fold left for the decode-prep launch, when that launch did not
        run (stock norm kernel)."""
        if self._kv_cache_saved_early:
            raise RuntimeError(
                "SGLANG_GLM_LOOP_QB_NORM_FOLD: KV rows were stored from an un-normed k_nope"
            )
        self._k_norm_pending = None
        shape = k_nope.shape
        return self.kv_a_layernorm(k_nope.reshape(-1, shape[-1])).view(shape)

    def _q_a_norm(self, q: torch.Tensor) -> torch.Tensor:
        if (
            self.q_a_norm_mxfp8
            and q.shape[0] > 0
            and q.dtype == torch.bfloat16
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.srt.layers.quantization.mxfp8_input import (
                Mxfp8SwizzledInput,
                attach_mxfp8_input,
            )

            norm = self.q_a_layernorm
            if self._can_skip_q_bf16_out():
                out = torch.empty((1, 1), dtype=q.dtype, device=q.device).expand(
                    q.shape
                )
                fp8, sf = rmsnorm_mxfp8_g32(
                    q, norm.weight, None, norm.variance_epsilon, skip_bf16_out=True
                )
            else:
                out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                fp8, sf = rmsnorm_mxfp8_g32(q, norm.weight, out, norm.variance_epsilon)
            attach_mxfp8_input(out, Mxfp8SwizzledInput(fp8, sf))
            return out
        min_rows = self.q_a_norm_fp8_min_rows
        if (
            min_rows is None
            or q.shape[0] <= min_rows
            or q.dtype != torch.bfloat16
            # The fused kernel's reduction order differs from the norm's
            # batch-invariant one, so a row count crossing min_rows would change it.
            or is_batch_invariant_mode_enabled()
        ):
            return self.q_a_layernorm(q)
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        norm = self.q_a_layernorm
        attach_g128_input(out, rmsnorm_g128(q, norm.weight, out, norm.variance_epsilon))
        return out

    def _qk_a_norm(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        fold_config: Optional[tuple[int, int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.q_a_norm_mxfp8
            and q.shape[0] > 0
            and q.dtype == torch.bfloat16
            and k_nope.dtype == torch.bfloat16
            and not is_batch_invariant_mode_enabled()
            and type(self.kv_a_layernorm) is RMSNorm
            and not self.kv_a_layernorm.cast_x_before_out_mul
            and self.kv_a_layernorm.variance_size_override is None
            and can_use_dual_rmsnorm_mxfp8_g32(q.shape[-1], k_nope.shape[-1], q.dtype)
        ):
            from sglang.srt.layers.quantization.mxfp8_input import (
                Mxfp8SwizzledInput,
                attach_mxfp8_input,
            )

            q_norm = self.q_a_layernorm
            k_norm = self.kv_a_layernorm
            if fold_config is not None:
                # SGLANG_GLM_LOOP_QB_NORM_FOLD: no norm launch. q_b_proj_forward runs the q_a RMSNorm + MXFP8 quant
                # in its GEMM's prologue; the fused W_UK + decode prep runs the kv_a RMSNorm on the raw k_nope.
                from sglang.srt.layers.quantization.mxfp8_input import (
                    QbNormFold,
                    attach_qb_norm_fold,
                )

                attach_qb_norm_fold(
                    q, QbNormFold(q_norm.weight, q_norm.variance_epsilon, fold_config)
                )
                self._k_norm_pending = (k_norm.weight, k_norm.variance_epsilon)
                return q, k_nope
            k_out = torch.empty(k_nope.shape, dtype=k_nope.dtype, device=k_nope.device)
            if self._can_skip_q_bf16_out():
                q_out = torch.empty((1, 1), dtype=q.dtype, device=q.device).expand(
                    q.shape
                )
                q_fp8, q_sf = fused_dual_rmsnorm_mxfp8_g32(
                    q,
                    q_norm.weight,
                    None,
                    q_norm.variance_epsilon,
                    k_nope,
                    k_norm.weight,
                    k_out,
                    k_norm.variance_epsilon,
                    skip_q_out=True,
                )
            else:
                q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                q_fp8, q_sf = fused_dual_rmsnorm_mxfp8_g32(
                    q,
                    q_norm.weight,
                    q_out,
                    q_norm.variance_epsilon,
                    k_nope,
                    k_norm.weight,
                    k_out,
                    k_norm.variance_epsilon,
                )
            attach_mxfp8_input(q_out, Mxfp8SwizzledInput(q_fp8, q_sf))
            return q_out, k_out
        if (
            not self.q_a_norm_mxfp8
            and (
                self.q_a_norm_fp8_min_rows is None
                or q.shape[0] <= self.q_a_norm_fp8_min_rows
            )
            and 0 < q.shape[0] <= 256
            and not is_batch_invariant_mode_enabled()
            and type(self.q_a_layernorm) is RMSNorm
            and self.q_a_layernorm.use_jit_rmsnorm
            and not self.q_a_layernorm.cast_x_before_out_mul
            and self.q_a_layernorm.variance_size_override is None
            and type(self.kv_a_layernorm) is RMSNorm
            and self.kv_a_layernorm.use_jit_rmsnorm
            and not self.kv_a_layernorm.cast_x_before_out_mul
            and self.kv_a_layernorm.variance_size_override is None
            and can_use_dual_rmsnorm(
                q,
                k_nope,
                self.q_a_layernorm.weight,
                self.kv_a_layernorm.weight,
            )
        ):
            q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            k_out = torch.empty(k_nope.shape, dtype=k_nope.dtype, device=k_nope.device)
            fused_dual_rmsnorm(
                q,
                self.q_a_layernorm.weight,
                q_out,
                self.q_a_layernorm.variance_epsilon,
                k_nope,
                self.kv_a_layernorm.weight,
                k_out,
                self.kv_a_layernorm.variance_epsilon,
            )
            return q_out, k_out
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if self.alt_stream is not None and get_is_capture_mode():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            q = self._q_a_norm(q)
            with torch.cuda.stream(self.alt_stream):
                k_nope = self.kv_a_layernorm(k_nope)
            current_stream.wait_stream(self.alt_stream)
            return q, k_nope
        return self._q_a_norm(q), self.kv_a_layernorm(k_nope)

    def _prepare_dcp_v_weights(self, group):
        weights = group.all_gather(self.w_vc.contiguous(), dim=0)
        cached = self._dcp_v_weights
        if cached is None:
            self._dcp_v_weights = weights
        else:
            # Captured graphs keep the gathered buffer's address on weight reload.
            cached.copy_(weights)
        return self._dcp_v_weights

    def is_dcp_mla_decode_phase(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if self.dcp_size == 1:
            return False
        mode = forward_batch.forward_mode
        return (
            mode.is_decode()
            or mode.is_target_verify()
            or mode.is_draft_extend_v2()
            # K3.1's sharded DSA prefill attends over the gathered KV instead; draft
            # extend covers ROCm's DSA draft, which shards KV like the target.
            # A gathered prefix attends this rank's heads, not merged partials.
            or (
                self.use_dsa
                and mode.is_extend()
                and not dsa_shards_index_k()
                and not is_dsa_dcp_gathered_prefill(forward_batch.attn_dcp_metadata)
            )
        )

    def is_dcp_q_replicate_phase(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if not get_parallel().dcp_replicate_q_proj or self.dcp_size == 1:
            return False
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            return True
        # DSA extend on HIP merges owned partials like decode, so replicating
        # q_b_proj replaces the per-layer [T, H, 576] Q all-gather there too.
        # A gathered prefix attends this rank's heads, so it needs the local Q.
        # On gfx950, Kimi-K3.1's sharded index-K prefill attends the gathered KV
        # with this rank's heads instead.
        return (
            self.use_dsa
            and _is_hip
            and mode.is_extend(include_draft_extend_v2=True)
            and not is_dsa_dcp_gathered_prefill(forward_batch.attn_dcp_metadata)
            and not (_is_gfx95_supported and dsa_shards_index_k())
        )

    def init_mla_forward(self: DeepseekV2AttentionMLA):
        self.flashinfer_mla_disable_ragged = (
            get_exec().kernel.flashinfer_mla_disable_ragged
        )

    def should_run_indexer(
        self: DeepseekV2AttentionMLA,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ) -> bool:
        """Whether this layer runs its own indexer vs reusing carried topk.

        skip_topk (shared) layers carry no indexer weights in the checkpoint,
        so they must reuse the carried topk and never run the indexer. Do NOT
        widen this to `or prev_topk_indices is None` (the upstream gate): that
        recomputes with an uninitialized indexer whenever cross-layer
        propagation is unavailable (e.g. the TBO op path drops topk_indices),
        reintroducing the >index_topk garbling. The is_nextn clause is the
        sole intentional fallback (the NextN layer has its own weights).

        Eager-MHA prefill calls this with no argument: it needs no topk for
        the current forward, but producer layers must still fill their indexer
        K cache for later MLA/decode; shared layers' cache is never read, so
        filling it is dead work.
        """
        return not self.skip_topk or (self.is_nextn and prev_topk_indices is None)

    def _can_fuse_bmm_into_attention(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if self.needs_unfused_mla_qkv:
            return False
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            return False
        if self.dcp_size > 1:
            return False
        # Like the DSA indexer eager region, this fusion is enabled for
        # non-speculative CUDA BCG prefill.
        if not is_in_prefill_graph_scope() or not is_graph_dsa_split_op_surface(
            forward_batch
        ):
            return False
        if not self.use_dsa:
            return False
        if self.use_deep_gemm_bmm:
            return False
        if is_kv_b_lora_active(self):
            return False
        if getattr(self, "learnable_sink_param", None) is not None:
            return False
        # The isolated 1-kernel graph is the bf16 fallback BMM. The fp8 and
        # DeepGEMM branches already use different fused paths.
        if self.w_kc.dtype == torch.float8_e4m3fn:
            return False
        if self.current_attention_backend not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            return False
        return True

    def _absorb_under_indexer_applies(
        self: DeepseekV2AttentionMLA,
        forward_batch: ForwardBatch,
        q_lora: Optional[torch.Tensor],
        prev_topk_indices: Optional[torch.Tensor],
        *,
        cp_overlap,
        q_replicate_active: bool,
        fuse_bmm_attention: bool,
    ) -> bool:
        """SGLANG_IDXTP_ABSORB_UNDER_INDEXER (idxtp-1): whether this captured target-verify call on a layer that
        runs the indexer issues q_b_proj and the query / KV prep (W_UK absorb, decode prep, rope, KV store) on
        alt_stream right after the indexer, joined before the attention, instead of q_b_proj before the indexer
        and the prep after it on the main stream. The same calls run in the same order on their stream: only
        the stream placement differs. Decode keeps its own fork above; the kimi_k3 flag path is left alone."""
        if envs.SGLANG_IDXTP_ABSORB_UNDER_INDEXER.get() not in (1, 2):
            # Default off: no import or further checks on any forward (eager prefill included).
            return False
        from sglang.srt.model_executor.runner import get_is_capture_mode

        return bool(
            self.alt_stream is not None
            and get_is_capture_mode()
            and forward_batch.forward_mode.is_target_verify()
            and self.use_dsa
            and q_lora is not None
            and self.should_run_indexer(prev_topk_indices)
            and cp_overlap is None
            and not q_replicate_active
            and not fuse_bmm_attention
            and self.dcp_size == 1
            and not self.dsa_decode_absorb_under_indexer
            and not _ENABLE_DSA_Q8KV8_BORN_FP8_Q
            and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        )

    def _decode_absorb_on_alt_stream(self: DeepseekV2AttentionMLA) -> bool:
        # Only the default bf16 absorb, which nothing downstream replaces: the
        # plain torch.bmm branch of forward_absorb_prepare's absorb chain.
        if _ENABLE_DSA_Q8KV8_BORN_FP8_Q or _SGLANG_EXPERIMENTAL_LORA_OPTI:
            return False
        if is_kv_b_lora_active(self):
            return False
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            return False
        if self.use_deep_gemm_bmm:
            return False
        if self.w_kc.dtype != torch.bfloat16:
            return False
        return True

    def _split_q_nope_pe(
        self: DeepseekV2AttentionMLA,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        k_pe = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)
        return q_nope, q_pe, k_pe

    def _absorb_q(
        self: DeepseekV2AttentionMLA,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        k_nope: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        w_kc: torch.Tensor,
        save_kv_early: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(q_nope, q_pe, k_pe, q_nope_out) by the default bf16 absorb, run ahead of
        the attention call; save_kv_early also stores this layer's KV now."""
        q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
        if uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend):
            # The raw-FP8 DSA route concats and casts q itself;
            # a bf16 [nope | rope] buffer adds a q_pe copy.
            q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
        else:
            q_all = q_nope.new_empty(
                q_nope.shape[:2] + (self.kv_lora_rank + self.qk_rope_head_dim,)
            )
            torch.bmm(
                q_nope.transpose(0, 1),
                w_kc,
                out=q_all.transpose(0, 1)[..., : self.kv_lora_rank],
            )
            q_all[..., self.kv_lora_rank :].copy_(q_pe)
            q_nope_out = q_all[..., : self.kv_lora_rank]
            q_pe = q_all[..., self.kv_lora_rank :]
        if save_kv_early:
            get_token_to_kv_pool().set_mla_kv_buffer(
                self.attn_mqa, KVWriteLoc.for_batch(forward_batch), k_nope, k_pe
            )
            self._kv_cache_saved_early = True
        return q_nope, q_pe, k_pe, q_nope_out

    def _make_mla_bmm_fusion_plan(
        self: DeepseekV2AttentionMLA,
        q: torch.Tensor,
        q_nope: torch.Tensor,
    ) -> MlaBmmFusionPlan:
        q_nope_out_buf = q.new_empty(
            (
                self.num_local_heads,
                q.shape[0],
                self.kv_lora_rank,
            )
        )
        q_nope_out_view = q_nope_out_buf.transpose(0, 1)
        attn_output_buf = q.new_empty(
            (
                q.shape[0],
                self.num_local_heads * self.kv_lora_rank,
            )
        )
        return MlaBmmFusionPlan(
            q_nope_t=q_nope.transpose(0, 1),
            q_nope_out_buf=q_nope_out_buf,
            q_nope_out_view=q_nope_out_view,
            attn_output_buf=attn_output_buf,
        )

    def _q8kv8_born_fp8_q_backend(
        self: DeepseekV2AttentionMLA,
        forward_batch: ForwardBatch,
        llama_4_scaling: Optional[torch.Tensor],
    ):
        """Return the DSA backend iff the born-fp8 q fast path can run.

        Gated by SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q (checked by the caller).
        When this returns a backend, the bf16 absorbed bmm + the standalone
        concat_and_cast_q_fp8_pad are replaced by one fused kernel that writes
        the fp8 q directly into the backend's q8kv8 buffer; q_nope_out becomes
        a NaN sentinel.  Every condition here must therefore guarantee that
        forward_extend consumes q via _forward_flashmla_sparse_q8kv8 and that
        nothing else reads q_nope_out's payload.
        """
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if self.needs_unfused_mla_qkv:
            return None
        if llama_4_scaling is not None:
            return None
        if _is_hip or _is_cpu:
            return None
        if self.current_attention_backend not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            return None
        if self.use_deep_gemm_bmm:
            return None
        w_kc = self.w_kc
        if w_kc is None or w_kc.dtype != torch.bfloat16:
            return None
        if is_kv_b_lora_active(self) or _SGLANG_EXPERIMENTAL_LORA_OPTI:
            return None
        # The fused kernel consumes the post-rope q_pe, so the eager rope
        # apply below must run (mirror of its condition).
        if self.rotary_emb is None:
            return None
        if self._fuse_rope_for_trtllm_mla(forward_batch):
            return None
        # Graph/compile surfaces run their own dispatch; the python-side
        # stash handshake is eager-only.
        if is_in_breakable_cuda_graph() or is_in_full_prefill_graph():
            return None
        if get_is_capture_mode():
            return None
        if self.dcp_size > 1:
            return None
        # Kernel shape constraints (tl.arange / tl.dot / block tiling).  K
        # (qk_nope_head_dim) needs only K % 16 == 0 and K <= 256: power-of-2
        # K (DeepSeek 128) takes the kernel's preload-once path, other K
        # (GLM-5 192) its split-K loop.
        k_dim = self.qk_nope_head_dim
        rope_dim = self.qk_rope_head_dim
        if k_dim < 16 or k_dim > 256 or k_dim % 16 != 0:
            return None
        if rope_dim <= 0 or (rope_dim & (rope_dim - 1)) != 0:
            return None
        if self.kv_lora_rank % 128 != 0:
            return None
        if tuple(w_kc.shape) != (self.num_local_heads, k_dim, self.kv_lora_rank):
            return None
        backend = get_attn_backend()
        eligible = getattr(backend, "q8kv8_born_fp8_q_eligible", None)
        if eligible is None or not eligible(forward_batch, self.num_local_heads):
            return None
        return backend

    def _loop_padded_query(
        self: DeepseekV2AttentionMLA,
        forward_batch: ForwardBatch,
        q_nope: torch.Tensor,
        *,
        uses_other_query_path: bool,
        llama_4_scaling: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """The zeroed head-padded buffer this GLM LoopLM slot assembles its MLA
        query in, or None to hand q_nope_out and q_pe to the backend apart.

        The W_UK bmm and the MRoPE write the real heads in place, so the sparse
        kernel reads the buffer without a concat or a per-call padded copy.
        """
        buffer = self.loop_query_buffer
        if (
            buffer is None
            or self.needs_unfused_mla_qkv
            or uses_other_query_path
            or llama_4_scaling is not None
        ):
            return None
        if self.current_attention_backend not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            return None
        if self.use_deep_gemm_bmm or self.w_kc.dtype != torch.bfloat16:
            return None
        if is_kv_b_lora_active(self) or _SGLANG_EXPERIMENTAL_LORA_OPTI:
            return None
        if not isinstance(self.rotary_emb, MRotaryEmbedding):
            return None
        backend = get_attn_backend()
        if not isinstance(backend, DeepseekSparseAttnBackend):
            return None
        num_heads = backend.loop_padded_query_heads(forward_batch, self.attn_mqa)
        if num_heads is None:
            return None
        return buffer.take(
            num_rows=q_nope.shape[0],
            num_heads=num_heads,
            head_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            dtype=q_nope.dtype,
            device=q_nope.device,
        )

    def prepare_q_latent_without_q_lora(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        q_replicate_active: bool,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if q_replicate_active:
            q = self.q_b_proj_replicated_forward(hidden_states)
        else:
            q = self.q_proj(hidden_states)[0].view(
                -1, self.num_local_heads, self.qk_head_dim
            )
        latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
        k_nope = latent_cache[..., : self.kv_lora_rank]
        k_nope = self.kv_a_layernorm(k_nope).unsqueeze(1)
        return q, latent_cache, k_nope, None

    def prepare_q_latent_and_absorb_without_q_lora(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        q_replicate_active: bool,
        prev_topk_indices: Optional[torch.Tensor],
        fuse_bmm_attention: bool = False,
    ) -> MlaQLatent:
        q, latent_cache, k_nope, topk_indices = self.prepare_q_latent_without_q_lora(
            positions,
            hidden_states,
            forward_batch,
            q_replicate_active=q_replicate_active,
            prev_topk_indices=prev_topk_indices,
        )
        # Only subclasses that set fuse_bmm_without_q_lora fuse here, in their override.
        return MlaQLatent(q, latent_cache, k_nope, topk_indices)

    def run_mla_indexer(
        self: DeepseekV2AttentionMLA,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        """Run the shared MLA / dense MHA indexer; MLA_ROCM bypasses this hook."""
        return self.indexer(
            x=hidden_states,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=self.layer_id,
            return_indices=return_indices,
        )

    def prepare_mla_qkv(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        q: Optional[torch.Tensor],
        q_pe: torch.Tensor,
        k: torch.Tensor,
        k_pe: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare absorbed Q and normalized KV on the unfused rotary path.

        Overrides that transform ``q`` must set ``needs_unfused_mla_qkv``.
        MLA_ROCM and fused rotary paths bypass this hook.
        """
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
        return q, q_pe, k, k_pe

    def forward_absorb_prepare(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.model_executor.runner import get_is_capture_mode

        # Q8KV8 q-prep/indexer overlap handshake (see the fork site below):
        # True between the alt-stream fork and its consumption in the born
        # block; also suppresses the duplicate split/rope on that path.
        self._q8kv8_qprep_overlap_pending = False
        # The fused 64-head decode prep applies this layer's MRoPE (forward_absorb_core
        # hands it over).
        self._loop_mrope_deferred = False
        # SGLANG_GLM_LOOP_H64_FUSED_WUK: W_UK left for FusedH64Prep's kernel (dsa_loop.DeferredWuk).
        self._deferred_wuk = None
        # SGLANG_GLM54_DEP_FRONT: the slot's front launch, handed to the fused decode.
        self._dep_front_prep = None
        self._kv_cache_saved_early = False
        self._k_norm_pending = None
        attention_output_gate = (
            self.prepare_attention_output_gate(hidden_states)
            if hasattr(self, "prepare_attention_output_gate")
            else None
        )

        cp_overlap = (
            DSAInterleaveCPIndexerOverlap(self, forward_batch)
            if self.use_dsa
            and is_interleave_extend(forward_batch)
            # The overlap helper calls the native indexer CUDA entry directly.
            and getattr(self.run_mla_indexer, "__func__", None)
            is DeepseekMLAForwardMixin.run_mla_indexer
            else None
        )
        fuse_bmm_attention = (
            (self.q_lora_rank is not None or self.fuse_bmm_without_q_lora)
            and self._can_fuse_bmm_into_attention(forward_batch)
            and (cp_overlap is None or cp_overlap.can_fuse_bmm)
        )
        # --dcp-replicate-q-proj: project full-head Q locally from pre-gathered
        # weights and skip the per-layer Q all-gather.
        q_replicate_active = (
            self.is_dcp_q_replicate_phase(forward_batch)
            and not self.use_deep_gemm_bmm
            and self.w_kc_qrep is not None
        )
        if q_replicate_active:
            # force standard absorb so the full-head w_kc bmm runs
            fuse_bmm_attention = False
        q_lora = None
        topk_indices = None
        q_nope = None
        q_pe = None
        k_pe = None
        q_nope_out_alt = None
        cp_early_kv = False
        fusion_plan: Optional[MlaBmmFusionPlan] = None
        # SGLANG_IDXTP_ABSORB_UNDER_INDEXER: the main stream while q_b_proj and the query / KV prep run on
        # alt_stream (None: stock placement).
        absorb_alt_main: Optional[torch.cuda.Stream] = None
        fuse_rope_for_trtllm_mla = self._fuse_rope_for_trtllm_mla(forward_batch)
        if self.q_lora_rank is not None:
            stock_query_path = (
                not fuse_bmm_attention
                and not q_replicate_active
                and cp_overlap is None
                and llama_4_scaling is None
                and attention_output_gate is None
                and not fuse_rope_for_trtllm_mla
            )
            dep_front = _dep_front_prepare(
                self,
                hidden_states,
                positions,
                forward_batch,
                prev_topk_indices,
                stock_query_path=stock_query_path,
            )
            if dep_front is not None:
                # The fused 64-head decode launches the front (qkv_a .. W_UK, MRoPE,
                # e4m3 query and KV rows) right before itself; nothing is left to store.
                self._dep_front_prep = dep_front
                self._kv_cache_saved_early = True
                topk_indices = maybe_capture_indexer_topk(
                    self.layer_id, prev_topk_indices
                )
                return (
                    None,
                    None,
                    dep_front.q,
                    None,
                    forward_batch,
                    zero_allocator,
                    positions,
                    topk_indices,
                    llama_4_scaling,
                    None,
                    *(
                        (attention_output_gate,)
                        if hasattr(self, "prepare_attention_output_gate")
                        else ()
                    ),
                )
            front = _mega_front_prepare(
                self,
                hidden_states,
                positions,
                forward_batch,
                prev_topk_indices,
                stock_query_path=stock_query_path,
            )
            if front is not None:
                # sgl-nvidia-mega's front unit ran qkv_a .. W_UK absorb + MRoPE and
                # wrote this slot's e4m3 KV rows; the split decode reads neither k_nope
                # nor k_pe (the pool casts on write, nothing left to store).
                q_nope_out, q_pe = front
                topk_indices = maybe_capture_indexer_topk(
                    self.layer_id, prev_topk_indices
                )
                self._kv_cache_saved_early = True
                return (
                    q_pe,
                    None,
                    q_nope_out,
                    None,
                    forward_batch,
                    zero_allocator,
                    positions,
                    topk_indices,
                    llama_4_scaling,
                    None,
                    *(
                        (attention_output_gate,)
                        if hasattr(self, "prepare_attention_output_gate")
                        else ()
                    ),
                )
            qkv_latent = _megakernel_qkv_latent(self, hidden_states, forward_batch)
            if qkv_latent is None:
                qkv_latent = get_attn_tp_context().fetch_qkv_latent()
            q, latent_cache = qkv_latent.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            k_nope = latent_cache[..., : self.kv_lora_rank]

            normed = _megakernel_qk_norms(self, q, k_nope)
            if normed is not None:
                q, k_nope = normed
            else:
                q, k_nope = self._qk_a_norm(
                    q,
                    k_nope,
                    self._qb_norm_fold_config(q, k_nope, forward_batch, cp_overlap),
                )

            # q_lora needed by indexer
            if self.use_dsa:
                if q_lora is None:
                    q_lora = q

            # Q projection/absorb is independent of the indexer in decode and verify.
            if (
                self.alt_stream is not None
                and get_is_capture_mode()
                and (
                    forward_batch.forward_mode.is_decode_or_idle()
                    or (
                        self.dsa_decode_absorb_under_indexer
                        and forward_batch.forward_mode.is_target_verify()
                    )
                )
                and q_lora is not None
                and (not q_replicate_active or self.dsa_decode_absorb_under_indexer)
            ):
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                if not self.dsa_decode_absorb_under_indexer:
                    k_nope = k_nope.unsqueeze(1)
                if self.should_run_indexer(prev_topk_indices):
                    topk_indices = self.run_mla_indexer(
                        hidden_states, q_lora, positions, forward_batch
                    )
                else:
                    # skip_topk reuses prev layer's indices; mirror into this
                    # layer's slot so the captured buffer matches what's used.
                    topk_indices = maybe_capture_indexer_topk(
                        self.layer_id, prev_topk_indices
                    )
                if self.dsa_decode_absorb_under_indexer:
                    # Captured after the indexer: replay follows the first-captured
                    # parent's stream; alt first would run the layer's rest on a new one.
                    with torch.cuda.stream(self.alt_stream):
                        k_nope = k_nope.unsqueeze(1)
                        q = (
                            self.q_b_proj_replicated_forward(q)
                            if q_replicate_active
                            else self.q_b_proj_forward(q)
                        )
                        if self._decode_absorb_on_alt_stream():
                            q_nope, q_pe, k_pe, q_nope_out_alt = self._absorb_q(
                                q,
                                latent_cache,
                                k_nope,
                                forward_batch,
                                w_kc=(
                                    self.w_kc_qrep if q_replicate_active else self.w_kc
                                ),
                                save_kv_early=self.rotary_emb is None,
                            )
                else:
                    # Issued after the indexer so the join stays on the main lane at graph replay.
                    with torch.cuda.stream(self.alt_stream):
                        q = self.q_b_proj_forward(q)
                current_stream.wait_stream(self.alt_stream)
            else:
                k_nope = k_nope.unsqueeze(1)

                # Eager interleave-CP extend on skip_topk layers: rotate
                # k_pe alone, pre-pack local KV to FP8 when raw-FP8 backend, and
                # launch async PCP KV all-gather on dsa_cp_kv immediately so it
                # overlaps with MLA Q-prep (q_b_proj + W_UK + q_pe RoPE) with zero
                # concurrent NCCL collectives on cp_group (safe under --enable-symm-mem).
                k_pe_early = None
                if (
                    cp_overlap is not None
                    and not self.should_run_indexer(prev_topk_indices)
                    and cp_overlap.can_early_kv_gather(
                        defer_materialization=fuse_rope_for_trtllm_mla
                    )
                    and isinstance(self.rotary_emb, MRotaryEmbedding)
                    and positions.ndim == 2
                    and self.rotary_emb.mrope_section
                    and not self.needs_unfused_mla_qkv
                    and getattr(self.prepare_mla_qkv, "__func__", None)
                    is DeepseekMLAForwardMixin.prepare_mla_qkv
                    and k_nope.shape[0] > 0
                ):
                    k_pe_local = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)
                    k_pe_early = self.rotary_emb.forward_single_triton(
                        positions, k_pe_local
                    )
                    cp_overlap.start_kv_gather(k_nope, k_pe_early)
                    cp_early_kv = True

                # called through the mixin (not self.) so the default-off path, which returns before touching any
                # attribute, also holds for duck-typed modules (unit tests' SimpleNamespace stand-ins)
                if DeepseekMLAForwardMixin._absorb_under_indexer_applies(
                    self,
                    forward_batch,
                    q_lora,
                    prev_topk_indices,
                    cp_overlap=cp_overlap,
                    q_replicate_active=q_replicate_active,
                    fuse_bmm_attention=fuse_bmm_attention,
                ):
                    # SGLANG_IDXTP_ABSORB_UNDER_INDEXER: fork here (q / k normed); q_b_proj runs on
                    # alt_stream once the indexer is enqueued (below), under DG logits + top-k.
                    absorb_alt_main = torch.cuda.current_stream()
                    self.alt_stream.wait_stream(absorb_alt_main)
                    if envs.SGLANG_IDXTP_ABSORB_UNDER_INDEXER.get() == 1:
                        # one-shot: the indexer's paged top-k makes alt_stream wait for the logits
                        self.indexer._idxtp_alt_after_logits = self.alt_stream
                elif q_replicate_active:
                    # full-head Q from the gathered weight (skips Q all-gather)
                    q = self.q_b_proj_replicated_forward(q)
                else:
                    q = self.q_b_proj_forward(q)

                # Hoist these above the DSA indexer split op so the indexer
                # and the composite bmm+attention split op are adjacent in FX.
                if fuse_bmm_attention:
                    q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                    fusion_plan = self._make_mla_bmm_fusion_plan(q, q_nope)

                # Q8KV8 q-prep/indexer overlap (opt-in): the born-fp8 q-prep
                # chain (split -> rope -> fused absorbed-bmm+cast, ~173us)
                # and the indexer chain both fork from the q_a_layernorm
                # output and never touch each other's tensors, so the q-prep
                # can run on alt_stream underneath the indexer.  The fork
                # must be enqueued BEFORE the indexer (a later wait_stream
                # would serialize behind it).  The born predicate itself
                # guarantees eager-only and the plain-rope branch (all fused
                # /skip-rope variants make it return None), so applying rope
                # here is exactly what the skipped block below would do.
                if (
                    _ENABLE_DSA_Q8KV8_QPREP_OVERLAP
                    and _ENABLE_DSA_Q8KV8_BORN_FP8_Q
                    and fusion_plan is None
                    and self.alt_stream is not None
                    and q_lora is not None
                    and self.rotary_emb is not None
                    and getattr(self.prepare_mla_qkv, "__func__", None)
                    is DeepseekMLAForwardMixin.prepare_mla_qkv
                ):
                    _born_backend_early = self._q8kv8_born_fp8_q_backend(
                        forward_batch, llama_4_scaling
                    )
                    if _born_backend_early is not None:
                        q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
                        _q_fp8 = _born_backend_early.q8kv8_acquire_born_q_buffer(
                            q_nope.shape[0],
                            self.num_local_heads,
                            self.kv_lora_rank + self.qk_rope_head_dim,
                            q_nope.device,
                        )
                        self.alt_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(self.alt_stream):
                            absorbed_bmm_concat_cast_q_fp8(
                                _q_fp8,
                                q_nope,
                                self.w_kc,
                                q_pe,
                                self.num_local_heads,
                            )
                        self._q8kv8_qprep_overlap_pending = True

                if q_lora is not None:
                    if self.should_run_indexer(prev_topk_indices):
                        if cp_overlap is not None:
                            topk_indices = cp_overlap.run_indexer(
                                x=hidden_states,
                                q_lora=q_lora,
                                positions=positions,
                                forward_batch=forward_batch,
                                layer_id=self.layer_id,
                                k_nope=k_nope,
                                latent_cache=latent_cache,
                            )
                        else:
                            topk_indices = self.run_mla_indexer(
                                hidden_states, q_lora, positions, forward_batch
                            )
                    else:
                        topk_indices = maybe_capture_indexer_topk(
                            self.layer_id, prev_topk_indices
                        )
                if cp_early_kv:
                    # k_pe was already rotated before launching early CP KV gather.
                    k_pe = k_pe_early
        elif self.fuse_bmm_without_q_lora:
            (
                q,
                latent_cache,
                k_nope,
                topk_indices,
                q_nope,
                q_pe,
                k_pe,
                q_nope_out_alt,
                fusion_plan,
            ) = self.prepare_q_latent_and_absorb_without_q_lora(
                positions,
                hidden_states,
                forward_batch,
                q_replicate_active=q_replicate_active,
                prev_topk_indices=prev_topk_indices,
                fuse_bmm_attention=fuse_bmm_attention,
            )
        else:
            q, latent_cache, k_nope, topk_indices = (
                self.prepare_q_latent_without_q_lora(
                    positions,
                    hidden_states,
                    forward_batch,
                    q_replicate_active=q_replicate_active,
                    prev_topk_indices=prev_topk_indices,
                )
            )

        if absorb_alt_main is not None:
            # SGLANG_IDXTP_ABSORB_UNDER_INDEXER: the indexer is enqueued on the main stream; q_b_proj and the
            # query / KV prep below go on alt_stream (behind the indexer's own alt work and, mode 1, its logits),
            # joined before return.
            after_logits = envs.SGLANG_IDXTP_ABSORB_UNDER_INDEXER.get() == 1 and (
                getattr(self.indexer, "_idxtp_alt_after_logits", None) is None
            )
            # not reached (another top-k path): mode-2 placement for this call; never left armed
            self.indexer._idxtp_alt_after_logits = None
            _count_absorb_under_indexer(after_logits)
            torch.cuda.set_stream(self.alt_stream)
            q = self.q_b_proj_forward(q)

        if q_nope is None:
            q_nope, q_pe, k_pe_split = self._split_q_nope_pe(q, latent_cache)
            if not cp_early_kv:
                k_pe = k_pe_split

        _kvb_q = None
        born_q_backend = None
        if (
            _ENABLE_DSA_Q8KV8_BORN_FP8_Q
            and fusion_plan is None
            and q_nope.dtype == torch.bfloat16
        ):
            born_q_backend = self._q8kv8_born_fp8_q_backend(
                forward_batch, llama_4_scaling
            )
        padded_query = self._loop_padded_query(
            forward_batch,
            q_nope,
            uses_other_query_path=(
                q_nope_out_alt is not None
                or q_replicate_active
                or fusion_plan is not None
                or born_q_backend is not None
                or cp_overlap is not None
                or self._q8kv8_qprep_overlap_pending
            ),
            llama_4_scaling=llama_4_scaling,
        )
        _fused_split_prep = False
        _pfk5_born_q = False
        _pfk5_q_ready = None
        if q_nope_out_alt is not None:
            q_nope_out = q_nope_out_alt
        elif q_replicate_active:
            # full-head absorb with the pre-gathered w_kc (q_nope already full-head)
            q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc_qrep).transpose(
                0, 1
            )
        elif getattr(self, "_kimi_split_gguf_kv_b", False):
            from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

            k_type = int(self.k_b_qweight_type.weight_type)
            q_nope_out = torch.stack(
                [
                    fused_mul_mat_gguf(q_nope[:, head], self.k_b_qweight[head], k_type)
                    for head in range(self.num_local_heads)
                ],
                dim=1,
            )
        elif fusion_plan is not None:
            # The composite split op fills q_nope_out_buf and attention reads
            # this transposed alias directly.
            q_nope_out = fusion_plan.q_nope_out_view
        elif born_q_backend is not None:
            # Born-fp8 q: skip the bf16 absorbed bmm entirely; the fused
            # bmm+concat+cast kernel (launched after rope below) writes the
            # fp8 q directly into the q8kv8 backend buffer.
            q_nope_out = None
        elif padded_query is not None:
            out_view = padded_query[:, : self.num_local_heads, : self.kv_lora_rank]
            if (
                get_is_capture_mode()
                and not is_batch_invariant_mode_enabled()
                and can_use_bf16_bmm_small_m(q_nope, self.w_kc)
                and (out_view.stride(0) * 2) % 16 == 0
                and (out_view.stride(1) * 2) % 16 == 0
                and out_view.data_ptr() % 16 == 0
            ):
                bf16_bmm_small_m(q_nope, self.w_kc, out=out_view)
            else:
                torch.bmm(
                    q_nope.transpose(0, 1),
                    self.w_kc,
                    out=out_view.transpose(0, 1),
                )
            q_nope_out = padded_query
        elif (
            q_fp8 := _megakernel_query_kv_write(
                self,
                forward_batch=forward_batch,
                q_nope=q_nope,
                q_pe=q_pe,
                k_nope=k_nope,
                k_pe=k_pe,
                llama_4_scaling=llama_4_scaling,
                cp_overlap=cp_overlap is not None,
            )
        ) is not None:
            # The KV rows are written; the backend takes the merged FP8 query.
            q_nope_out, q_pe = q_fp8, None
            self._kv_cache_saved_early = True
        else:
            kv_b_lora = kv_b_lora_correction(self)
            if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                # Fork the kv_b q-correction A-step onto the LoRA side stream to overlap the bmm.
                from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                    kv_b_lora_q_prepare,
                )

                _kvb_q = kv_b_lora_q_prepare(self, q_nope)
            elif kv_b_lora == "v2":
                from sglang.srt.lora.dense import mla_correction

                _kvb_q = mla_correction.prepare_q_correction(self, q_nope)

            if self.use_deep_gemm_bmm:
                (
                    q_nope_val,
                    q_nope_scale,
                    masked_m,
                    expected_m,
                    aligned_m,
                ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                    q_nope.transpose(0, 1)
                )
                q_nope_out = q_nope.new_empty(
                    (self.num_local_heads, aligned_m, self.kv_lora_rank)
                )
                deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                    (q_nope_val, q_nope_scale),
                    (self.w_kc, self.w_scale_k),
                    q_nope_out,
                    masked_m,
                    expected_m,
                )
                q_nope_out = q_nope_out[:, :expected_m, :]
            elif self.w_kc.dtype == torch.float8_e4m3fn and not _is_sail:
                # bmm_fp8 is a CUDA (flashinfer) kernel; XPU takes the bf16 upcast path.
                if _is_cpu or _is_xpu:
                    q_nope_out = torch.bmm(
                        q_nope.to(torch.bfloat16).transpose(0, 1),
                        self.w_kc.to(torch.bfloat16) * self.w_scale,
                    )
                else:
                    # fix bmm_fp8 error under cublas12.9 caused by bumpallocator, detail in pr#11612
                    q_nope_val, q_nope_scale = per_tensor_quant_mla_fp8(
                        q_nope.transpose(0, 1),
                        (
                            torch.zeros((1,), dtype=torch.float32, device=q_nope.device)
                            if _is_cublas_ge_129
                            else zero_allocator.allocate(1)
                        ),
                    )
                    q_nope_out = bmm_fp8(
                        q_nope_val,
                        self.w_kc,
                        q_nope_scale,
                        self.w_scale,
                        torch.bfloat16,
                    )
            elif (
                get_is_capture_mode()
                and not is_batch_invariant_mode_enabled()
                and can_use_bf16_bmm_small_m(q_nope, self.w_kc)
            ):
                _fused_split_prep = False
                if (
                    padded_query is None
                    and self.rotary_emb is not None
                    and not self._fuse_rope_for_trtllm_mla(forward_batch)
                    and not self._q8kv8_qprep_overlap_pending
                    and not self.needs_unfused_mla_qkv
                    and not self._kv_cache_saved_early
                    and k_nope is not None
                    and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                    and kv_b_lora is None
                    and not (
                        self.current_attention_backend
                        in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
                        and cp_overlap is None
                        and born_q_backend is None
                        and fusion_plan is None
                        and llama_4_scaling is None
                        and q_pe.dtype == k_nope.dtype == k_pe.dtype == torch.bfloat16
                        and dsa_loop.fused_h64_prep_applies(
                            get_attn_backend(),
                            layer=self.attn_mqa,
                            forward_batch=forward_batch,
                            rows=q_pe.shape[0],
                            positions=positions,
                            rotary_emb=self.rotary_emb,
                        )
                    )
                    and dsa_loop.split_prep_applies(
                        get_attn_backend(),
                        layer=self.attn_mqa,
                        forward_batch=forward_batch,
                        q_pe=q_pe,
                        k_nope=k_nope,
                        k_pe=k_pe,
                        rotary_emb=self.rotary_emb,
                        positions=positions,
                    )
                ):
                    fused_res = dsa_loop.run_split_prep_with_wuk_bmm(
                        get_attn_backend(),
                        layer=self.attn_mqa,
                        forward_batch=forward_batch,
                        q_nope=q_nope,
                        w_kc=self.w_kc,
                        q_pe=q_pe,
                        k_nope=k_nope,
                        k_pe=k_pe,
                        rotary_emb=self.rotary_emb,
                        positions=positions,
                        k_norm=self._k_norm_pending,
                    )
                    if fused_res is not None:
                        q_nope_out_fused, q_pe_rotated = fused_res
                        q_nope_out = q_nope_out_fused.transpose(0, 1)
                        q_pe = q_pe_rotated
                        self._kv_cache_saved_early = True
                        _fused_split_prep = True
                        # The launch normed k_nope into the KV rows; nothing reads k_nope after it.
                        self._k_norm_pending = None
                if (
                    not _fused_split_prep
                    and os.environ.get("SGLANG_GLM_LOOP_H64_FUSED_WUK", "0") == "1"
                    and q_nope.shape[1] == 64
                    and padded_query is None
                    and self.rotary_emb is not None
                    and not self.needs_unfused_mla_qkv
                    and not self._kv_cache_saved_early
                    and not self._q8kv8_qprep_overlap_pending
                    and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                    and kv_b_lora is None
                    and k_nope is not None
                    and self.current_attention_backend
                    in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
                    and cp_overlap is None
                    and born_q_backend is None
                    and fusion_plan is None
                    and llama_4_scaling is None
                    and q_pe.dtype == k_nope.dtype == k_pe.dtype == torch.bfloat16
                    and not self.is_dcp_mla_decode_phase(forward_batch)
                    and dsa_loop.fused_h64_prep_applies(
                        get_attn_backend(),
                        layer=self.attn_mqa,
                        forward_batch=forward_batch,
                        rows=q_pe.shape[0],
                        positions=positions,
                        rotary_emb=self.rotary_emb,
                    )
                ):
                    _wuk_out = torch.empty(
                        (q_nope.shape[0], q_nope.shape[1], self.w_kc.shape[2]),
                        dtype=torch.bfloat16,
                        device=q_nope.device,
                    )
                    self._deferred_wuk = dsa_loop.DeferredWuk(
                        q_nope, self.w_kc, _wuk_out
                    )
                    q_nope_out = _wuk_out.transpose(0, 1)
                elif not _fused_split_prep:
                    q_nope_out = bf16_bmm_small_m(q_nope, self.w_kc).transpose(0, 1)
            else:
                _fused_split_prep = False
                _pfk5_born_q = _pfk5_born_q_applies(
                    self,
                    forward_batch,
                    q_nope=q_nope,
                    q_pe=q_pe,
                    cp_overlap=cp_overlap,
                    kv_b_lora=kv_b_lora,
                    llama_4_scaling=llama_4_scaling,
                    fuse_rope_for_trtllm_mla=fuse_rope_for_trtllm_mla,
                )
                if _pfk5_born_q:
                    # pfk-5 R1: W_UK runs in the born-fp8 q kernel once q_pe is rotated.
                    q_nope_out = None
                else:
                    q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc)

            if q_nope_out is not None:
                q_nope_out = q_nope_out.transpose(0, 1)
            if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                    kv_b_lora_q_apply,
                )

                q_nope_out = kv_b_lora_q_apply(self, q_nope, q_nope_out, _kvb_q)
            elif kv_b_lora == "v2":
                q_nope_out = mla_correction.apply_correction(_kvb_q, q_nope_out)
            elif kv_b_lora == "legacy":
                from sglang.srt.lora import deepseek_mla_correction

                q_nope_out = deepseek_mla_correction.apply_q_correction(
                    self, q_nope, q_nope_out
                )

        if self._k_norm_pending is not None:
            # The fold's decode-prep launch did not take this call: norm k_nope before its other consumers.
            k_nope = self._flush_k_norm(k_nope)

        if (
            self.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
            and not self.needs_unfused_mla_qkv
            and not self._kv_cache_saved_early
            and not self._q8kv8_qprep_overlap_pending
            and cp_overlap is None
            and born_q_backend is None
            and fusion_plan is None
            and llama_4_scaling is None
            and k_nope is not None
            and q_nope_out is not None
            and q_nope_out.dtype
            == q_pe.dtype
            == k_nope.dtype
            == k_pe.dtype
            == torch.bfloat16
            and dsa_loop.fused_h64_prep_applies(
                get_attn_backend(),
                layer=self.attn_mqa,
                forward_batch=forward_batch,
                rows=q_pe.shape[0],
                positions=positions,
                rotary_emb=self.rotary_emb,
            )
        ):
            self._loop_mrope_deferred = True
            if padded_query is not None:
                q_nope_out = padded_query[..., : self.kv_lora_rank]
        elif padded_query is not None:
            k_pe = self.rotary_emb.forward_into(
                positions,
                q_pe,
                k_pe,
                query_out=padded_query[:, : self.num_local_heads, self.kv_lora_rank :],
            )
            if get_attn_backend().loop_padded_query_is_split(forward_batch):
                q_nope_out = padded_query[..., : self.kv_lora_rank]
                q_pe = padded_query[..., self.kv_lora_rank :]
            else:
                # The rotated q_pe lives in padded_query, which the backend reads whole.
                q_pe = None
        elif (
            self.rotary_emb is not None
            and not fuse_rope_for_trtllm_mla
            # Already applied at the q-prep/indexer overlap fork or fused W_UK+prep.
            and not self._q8kv8_qprep_overlap_pending
            and not _fused_split_prep
        ):
            if self._deferred_wuk is not None:
                # The fused 64-head prep does not apply: run the deferred W_UK first.
                self._deferred_wuk.flush()
                self._deferred_wuk = None
            if cp_early_kv:
                # k_pe was already rotated before launching early CP KV gather.
                q_pe = self.rotary_emb.forward_single_triton(positions, q_pe)
            else:
                q_pe_rotated = None
                if (
                    not self.needs_unfused_mla_qkv
                    and not self._kv_cache_saved_early
                    and k_nope is not None
                    and dsa_loop.split_prep_applies(
                        get_attn_backend(),
                        layer=self.attn_mqa,
                        forward_batch=forward_batch,
                        q_pe=q_pe,
                        k_nope=k_nope,
                        k_pe=k_pe,
                        rotary_emb=self.rotary_emb,
                        positions=positions,
                    )
                ):
                    q_pe_rotated = dsa_loop.run_split_prep(
                        get_attn_backend(),
                        layer=self.attn_mqa,
                        forward_batch=forward_batch,
                        q_pe=q_pe,
                        k_nope=k_nope,
                        k_pe=k_pe,
                        rotary_emb=self.rotary_emb,
                        positions=positions,
                    )
                if (
                    q_pe_rotated is None
                    and _pfk5_born_q
                    and born_q_backend is None
                    and _pfk5_fold_rope(self, q_nope, q_pe)
                    and getattr(self.prepare_mla_qkv, "__func__", None)
                    is DeepseekMLAForwardMixin.prepare_mla_qkv
                ):
                    # pfk-5 R1 v3: the joint q/k mrope writes the rotated q rope half straight into the
                    # merged e4m3 query; q_pe stays the unrotated input (only the stock fallback in
                    # _pfk5_finish_born_q reads it).
                    _pfk5_q_ready = pfk5_glue.merged_q_buffer(q_nope, self.w_kc, q_pe.shape[-1])
                    _pfk5_k_pe = self.rotary_emb.forward_into_fp8(
                        positions, q_pe, k_pe, _pfk5_q_ready[:, :, self.kv_lora_rank :]
                    )
                    if _pfk5_k_pe is None:
                        _pfk5_q_ready = None
                    else:
                        k_pe = _pfk5_k_pe
                if q_pe_rotated is not None:
                    # The KV rows are stored (rotated, e4m3); the backend skips its store.
                    q_pe = q_pe_rotated
                    self._kv_cache_saved_early = True
                elif _pfk5_q_ready is None:
                    q_nope_out, q_pe, k_nope, k_pe = self.prepare_mla_qkv(
                        positions, q_nope_out, q_pe, k_nope, k_pe, forward_batch
                    )
        if self._deferred_wuk is not None and not self._loop_mrope_deferred:
            self._deferred_wuk.flush()
            self._deferred_wuk = None

        if absorb_alt_main is not None:
            # Join: the attention (main stream) reads the query and the stored KV rows. Tensors made on
            # alt_stream are recorded on the main stream; the inputs it read stay referenced until here.
            torch.cuda.set_stream(absorb_alt_main)
            for t in (q, q_pe, q_nope_out, k_nope, k_pe, padded_query):
                if isinstance(t, torch.Tensor):
                    t.record_stream(absorb_alt_main)
            absorb_alt_main.wait_stream(self.alt_stream)

        if born_q_backend is not None:
            # Born-fp8 q (SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q): one fused
            # kernel replaces bmm -> bf16 q_nope_out ->
            # concat_and_cast_q_fp8_pad.  q_nope is the pre-absorb bf16 view
            # (rope only touched the disjoint q_pe columns) and q_pe carries
            # the post-rope values.  The stash is consumed by
            # _forward_flashmla_sparse_q8kv8; q_nope_out becomes a
            # NaN-poisoned shape-only sentinel.
            num_tokens = q_nope.shape[0]
            if self._q8kv8_qprep_overlap_pending:
                # q_fp8 was produced on alt_stream at the fork above; join so
                # everything downstream (incl. the next layer's fork, which
                # reuses the single born-q slot) orders after it.
                torch.cuda.current_stream().wait_stream(self.alt_stream)
                self._q8kv8_qprep_overlap_pending = False
            else:
                q_fp8 = born_q_backend.q8kv8_acquire_born_q_buffer(
                    num_tokens,
                    self.num_local_heads,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    q_nope.device,
                )
                absorbed_bmm_concat_cast_q_fp8(
                    q_fp8, q_nope, self.w_kc, q_pe, self.num_local_heads
                )
            born_q_backend.q8kv8_stash_born_q(
                padded_extend_real_tokens(q_nope.shape[0], forward_batch) or num_tokens,
                self.attn_mqa.layer_id,
            )
            q_nope_out = born_q_backend.q8kv8_born_q_sentinel(
                num_tokens, self.num_local_heads, self.kv_lora_rank, q_nope.device
            )

        if cp_overlap is not None:
            q_nope_out, q_pe, k_nope, k_pe, topk_indices = cp_overlap.prepare_qkv(
                q_nope_out,
                q_pe,
                k_nope,
                k_pe,
                topk_indices,
                defer_materialization=fuse_rope_for_trtllm_mla,
            )
            if _pfk5_born_q:
                q_nope_out, q_pe = _pfk5_finish_born_q(
                    self, q_nope, q_pe, k_nope, k_pe, prefilled=_pfk5_q_ready, positions=positions
                )
        else:
            k_nope, k_pe = prepare_kv_for_attention(
                self,
                forward_batch,
                k_nope,
                k_pe,
                defer_materialization=fuse_rope_for_trtllm_mla,
            )

        # all_gather q_pe, q_nope_out,take tp8 as an example， q_pe [B, H, ROPE_DIM], q_nope_out [B, H, NOPE_DIM] gathered to [B, H * dcp_world_size, ROPE_DIM] [B, H * dcp_world_size, NOPE_DIM] for decode batch, and all gather k_pe, k_nope for extend batch.
        if self.dcp_size > 1:
            if self.is_dcp_mla_decode_phase(forward_batch):
                if not q_replicate_active:
                    q_nope_out, q_pe = all_gather_q_for_mla_decode(
                        q_nope_out=q_nope_out,
                        q_pe=q_pe,
                    )
            elif forward_batch.forward_mode.is_extend():
                # for extend, gather kv
                if not self.use_dsa:
                    bcg_dcp_extend_kv_gather(
                        get_token_to_kv_pool(),
                        self.attn_mqa,
                        forward_batch,
                        self.kv_lora_rank,
                        k_nope,
                        k_pe,
                    )
            else:
                logger.warning(
                    f"not supported forward_mode {forward_batch.forward_mode}"
                )

        return (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            forward_batch,
            zero_allocator,
            positions,
            topk_indices,
            llama_4_scaling,
            fusion_plan,
            # Bailing's DsV3MLA appends its own gate to inner_state, so this
            # slot is emitted only for models owning the gate hook.
            *(
                (attention_output_gate,)
                if hasattr(self, "prepare_attention_output_gate")
                else ()
            ),
        )

    def forward_absorb_core(
        self: DeepseekV2AttentionMLA,
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        llama_4_scaling,
        fusion_plan: Optional[MlaBmmFusionPlan] = None,
        attention_output_gate: Optional[torch.Tensor] = None,
    ):
        save_kv_cache = self.save_kv_cache and not self._kv_cache_saved_early

        if self.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            extra_args = {}
            if getattr(self, "learnable_sink_param", None) is not None:
                extra_args["attn_sink"] = self.learnable_sink_param
            _deferred_wuk = getattr(self, "_deferred_wuk", None)
            _dep_front_prep = getattr(self, "_dep_front_prep", None)
            self._dep_front_prep = None
            if _dep_front_prep is not None:
                extra_args["loop_mrope"] = _dep_front_prep
            elif getattr(self, "_loop_mrope_deferred", False):
                extra_args["loop_mrope"] = (
                    (self.rotary_emb, positions)
                    if _deferred_wuk is None
                    else (self.rotary_emb, positions, _deferred_wuk)
                )
            elif _deferred_wuk is not None:
                _deferred_wuk.flush()
            self._deferred_wuk = None
            if q_pe is not None and self._fuse_rope_for_trtllm_mla(forward_batch):
                extra_args.update(
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    is_neox=self.rotary_emb.is_neox_style,
                    llama_4_scaling=llama_4_scaling,
                )
            # SailFlashMLABackend consumes the split q/k and has no
            # llama_4_scaling argument of its own, so scale both halves before
            # dispatch. The concat branch below scales the joined q instead.
            if (
                llama_4_scaling is not None
                and self.current_attention_backend == "flashmla"
            ):
                q_nope_out *= llama_4_scaling
                if q_pe is not None:
                    q_pe *= llama_4_scaling
            if fusion_plan is not None:
                self._eager_bmm_attention(
                    fusion_plan.q_nope_t,
                    self.w_kc,
                    fusion_plan.q_nope_out_buf,
                    q_nope_out,
                    k_nope,
                    fusion_plan.attn_output_buf,
                    save_kv_cache,
                    q_pe,
                    k_pe,
                    cos_sin_cache=extra_args.get("cos_sin_cache"),
                    is_neox=extra_args.get("is_neox"),
                    llama_4_scaling=extra_args.get("llama_4_scaling"),
                    topk_indices=topk_indices,
                )
                attn_output = fusion_plan.attn_output_buf
            elif self.is_dcp_mla_decode_phase(forward_batch):
                # set return_lse=True to correct attn_output
                attn_output, lse = self.attn_mqa_for_dcp_decode(
                    q_nope_out,
                    k_nope,
                    k_nope,
                    forward_batch,
                    save_kv_cache=save_kv_cache,
                    q_rope=q_pe,
                    k_rope=k_pe,
                    **extra_args,
                    **(
                        dict(topk_indices=topk_indices)
                        if topk_indices is not None
                        else {}
                    ),
                )
            else:
                fold_offered = not _plmk2_back_claims(
                    self, forward_batch, q_nope_out, attention_output_gate
                ) and _mega_back_fold_request(
                    self, forward_batch, attention_output_gate
                )
                attn_output = self.attn_mqa(
                    q_nope_out,
                    k_nope,
                    k_nope,
                    forward_batch,
                    save_kv_cache=save_kv_cache,
                    q_rope=q_pe,
                    k_rope=k_pe,
                    **extra_args,
                    **(
                        dict(topk_indices=topk_indices)
                        if topk_indices is not None
                        else {}
                    ),
                )
                if _deferred_wuk is not None and not _deferred_wuk.done:
                    raise RuntimeError(
                        "the deferred W_UK (SGLANG_GLM_LOOP_H64_FUSED_WUK) never ran"
                    )
                if fold_offered:
                    from sglang.srt.kernel_plugins.nvidia import (
                        glm_loop_back_binding,
                    )

                    folded = glm_loop_back_binding.take_fold()
                    if folded is not None:
                        # The back unit already ran attention + W_UV + MXFP8 quant.
                        return _finish_absorb_output(
                            self, folded, attention_output_gate, topk_indices
                        )
        else:
            q = torch.cat([q_nope_out, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe], dim=-1)

            # Apply llama 4 scaling if provided
            if llama_4_scaling is not None:
                q *= llama_4_scaling

            attn_output = self.attn_mqa(
                q,
                k,
                k_nope,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **(dict(topk_indices=topk_indices) if topk_indices is not None else {}),
            )

        dcp_v_projected = False
        # correct attn_output with respect to lse from other ranks
        if self.is_dcp_mla_decode_phase(forward_batch):
            attn_output = attn_output.view(
                -1,
                self.num_local_heads * self.dcp_size,
                self.kv_lora_rank,
            )
            if get_in_autotune_dummy_run():
                # The synthetic FlashInfer MoE autotune pass discards model
                # outputs. Avoid an unnecessary cross-node MNNVL exchange of
                # zero attention partials.
                attn_output = _select_local_dcp_heads_for_autotune(
                    attn_output, self.num_local_heads
                )
            else:
                dcp_comm_backend = get_parallel().dcp_comm_backend
                is_lse_base_on_e = is_mla_dcp_lse_base_on_e(
                    self.current_attention_backend
                )
                if dcp_comm_backend in ("a2a", "fi_a2a"):
                    # A head's linear V projection commutes with its LSE-weighted
                    # reduction. Exchange the narrower projected partials.
                    if (
                        self.dcp_v_preproject
                        and self.use_dsa
                        and (
                            # gfx950: the unprojected xGMI exchange bottlenecks decode
                            attn_output.shape[0] >= (32 if _is_gfx95_supported else 512)
                            # the push-combine reduce wins at any batch size
                            or dcp_push_combine_fits(
                                attn_output.shape[0] * self.num_local_heads
                            )
                        )
                        and self.w_vc is not None
                        and self.w_vc.dtype == torch.bfloat16
                        and not self.use_deep_gemm_bmm
                        and self.v_head_dim < self.kv_lora_rank
                        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                        and not is_kv_b_lora_active(self)
                    ):
                        weights = self._dcp_v_weights
                        if (
                            weights is None
                            and not torch.cuda.is_current_stream_capturing()
                        ):
                            weights = self._prepare_dcp_v_weights(
                                get_parallel().dcp_group
                            )
                        if weights is not None:
                            attn_output = torch.bmm(
                                attn_output.transpose(0, 1), weights
                            ).transpose(0, 1)
                            dcp_v_projected = True
                    reduced = None
                    if dcp_v_projected:
                        # One kernel pushes the peers' heads over NVLink and
                        # combines this rank's by LSE.
                        reduced = dcp_push_combine_reduce(
                            attn_output,
                            lse,
                            get_parallel().dcp_group,
                            is_lse_base_on_e=is_lse_base_on_e,
                        )
                    if reduced is not None:
                        attn_output = reduced.view(
                            -1, self.num_local_heads, self.v_head_dim
                        )
                    else:
                        # A2A exchange of head partials + LSE, then local Triton combine.
                        if not (self.use_dsa and dsa_shards_index_k()):
                            # K3.1's DSA partials are strided views the pack reads as is
                            attn_output = attn_output.contiguous()
                            lse = lse.contiguous()
                        attn_output = dcp_a2a_lse_reduce(
                            attn_output,
                            lse,
                            get_parallel().dcp_group,
                            is_lse_base_on_e=is_lse_base_on_e,
                            comm_backend=dcp_comm_backend,
                        )
                else:
                    attn_output = cp_lse_ag_out_rs_mla(
                        attn_output,
                        lse,
                        get_parallel().dcp_group,
                        is_lse_base_on_e=is_lse_base_on_e,
                    )
                    attn_output = attn_output.transpose(0, 1)
        if dcp_v_projected:
            return _finish_absorb_output(
                self, attn_output.flatten(1, 2), attention_output_gate, topk_indices
            )
        attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)

        _kvb_v = None
        kv_b_lora = kv_b_lora_correction(self)
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Fork the kv_b v-correction A-step onto the LoRA side stream to overlap the bmm.
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_prepare,
            )

            _kvb_v = kv_b_lora_v_prepare(self, attn_output)
        elif kv_b_lora == "v2":
            from sglang.srt.lora.dense import mla_correction

            _kvb_v = mla_correction.prepare_v_correction(self, attn_output)

        use_o_proj_mxfp8 = (
            attention_output_gate is None
            and not _SGLANG_EXPERIMENTAL_LORA_OPTI
            and kv_b_lora is None
            and not getattr(self, "_kimi_split_gguf_kv_b", False)
            and not self.use_deep_gemm_bmm
            and not _is_musa
            and self.w_vc.dtype == torch.bfloat16
        )
        if use_o_proj_mxfp8:
            from sglang.srt.layers.quantization.mxfp8_input import (
                Mxfp8SwizzledInput,
                accepts_mxfp8_swizzled_input,
            )
            from sglang.srt.model_executor.runner import get_is_capture_mode

            if envs.SGLANG_PLMK2_BACK.get():
                from sglang.srt.kernel_plugins.nvidia import plmk2_back_binding

                fused_out = plmk2_back_binding.run(
                    self, attn_output, forward_batch, attention_output_gate
                )
                if fused_out is not None:
                    return _absorb_output_tail(self, fused_out, topk_indices)
            if envs.SGLANG_DEPMK_BACK.get():
                from sglang.srt.kernel_plugins.nvidia import depmk_back_binding

                fused_out = depmk_back_binding.run(self, attn_output, forward_batch)
                if fused_out is not None:
                    return _absorb_output_tail(self, fused_out, topk_indices)
            if (
                get_is_capture_mode()
                and not is_batch_invariant_mode_enabled()
                and accepts_mxfp8_swizzled_input(self.o_proj)
                and can_use_bf16_bmm_small_m_mxfp8(attn_output, self.w_vc)
            ):
                attn_bmm_output = Mxfp8SwizzledInput(
                    *bf16_bmm_small_m_mxfp8(attn_output, self.w_vc)
                )
                return _finish_absorb_output(
                    self, attn_bmm_output, attention_output_gate, topk_indices
                )
            if (
                pfk5_glue.glue_mask() & 2
                and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
                and not is_batch_invariant_mode_enabled()
                and accepts_mxfp8_swizzled_input(self.o_proj)
                and pfk5_glue.wuv_supported(attn_output, self.w_vc)
            ):
                # pfk-5 R2: W_UV with the o_proj MXFP8 quantization in its epilogue (bitwise vs
                # project_mla_values + mxfp8_quantize_swizzled).
                pfk5_glue.CALLS["r2"] += 1
                attn_bmm_output = Mxfp8SwizzledInput(
                    *pfk5_glue.wuv_bmm_mxfp8_tma(attn_output, self.w_vc)
                )
                return _finish_absorb_output(
                    self, attn_bmm_output, attention_output_gate, topk_indices
                )

        attn_bmm_output = self.project_mla_values(attn_output, zero_allocator)
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_apply,
            )

            attn_bmm_output = kv_b_lora_v_apply(
                self, attn_output, attn_bmm_output, _kvb_v
            )
        elif kv_b_lora == "v2":
            attn_bmm_output = mla_correction.apply_correction(_kvb_v, attn_bmm_output)
        elif kv_b_lora == "legacy":
            from sglang.srt.lora import deepseek_mla_correction

            attn_bmm_output = deepseek_mla_correction.apply_v_correction(
                self, attn_output, attn_bmm_output
            )
        return _finish_absorb_output(
            self, attn_bmm_output, attention_output_gate, topk_indices
        )

    def project_mla_values(
        self: DeepseekV2AttentionMLA,
        attn_output: torch.Tensor,
        zero_allocator: BumpAllocator,
    ) -> torch.Tensor:
        """Expand latent values before LoRA correction and output gating.

        MLA_ROCM uses its own projection and bypasses this hook.
        """
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

            v_type = int(self.v_b_qweight_type.weight_type)
            attn_bmm_output = torch.stack(
                [
                    fused_mul_mat_gguf(
                        attn_output[:, head], self.v_b_qweight[head], v_type
                    )
                    for head in range(self.num_local_heads)
                ],
                dim=1,
            ).flatten(1, 2)
        elif self.use_deep_gemm_bmm:
            (
                attn_output_val,
                attn_output_scale,
                masked_m,
                expected_m,
                aligned_m,
            ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                attn_output.transpose(0, 1)
            )
            attn_bmm_output = attn_output.new_empty(
                (self.num_local_heads, aligned_m, self.v_head_dim)
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (attn_output_val, attn_output_scale),
                (self.w_vc, self.w_scale_v),
                attn_bmm_output,
                masked_m,
                expected_m,
            )
            attn_bmm_output = (
                attn_bmm_output[:, :expected_m, :].transpose(0, 1).flatten(1, 2)
            )
        elif self.w_vc.dtype == torch.float8_e4m3fn and not _is_sail:
            if _is_cpu or _is_xpu:
                attn_bmm_output = torch.bmm(
                    attn_output.to(torch.bfloat16).transpose(0, 1),
                    self.w_vc.to(torch.bfloat16) * self.w_scale,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
            else:
                attn_output_val, attn_output_scale = per_tensor_quant_mla_fp8(
                    attn_output.transpose(0, 1),
                    (
                        torch.zeros(
                            (1,), dtype=torch.float32, device=attn_output.device
                        )
                        if _is_cublas_ge_129
                        else zero_allocator.allocate(1)
                    ),
                )
                attn_bmm_output = bmm_fp8(
                    attn_output_val,
                    self.w_vc,
                    attn_output_scale,
                    self.w_scale,
                    torch.bfloat16,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        elif _is_musa:
            attn_bmm_output = torch.bmm(
                attn_output.to(torch.bfloat16).transpose(0, 1), self.w_vc
            )
            attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        else:
            from sglang.srt.model_executor.runner import get_is_capture_mode

            attn_bmm_output = torch.empty(
                (attn_output.shape[0], self.num_local_heads * self.v_head_dim),
                dtype=attn_output.dtype,
                device=attn_output.device,
            )
            out_view = attn_bmm_output.view(-1, self.num_local_heads, self.v_head_dim)
            if (
                get_is_capture_mode()
                and not is_batch_invariant_mode_enabled()
                and can_use_bf16_bmm_small_m(attn_output, self.w_vc)
            ):
                bf16_bmm_small_m(attn_output, self.w_vc, out=out_view)
            else:
                torch.bmm(
                    attn_output.transpose(0, 1),
                    self.w_vc,
                    out=out_view.transpose(0, 1),
                )
        return attn_bmm_output

    def _fuse_rope_for_trtllm_mla(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """
        Check if we should skip rope and do fused rope+quantize for TRTLLM MLA decode in fp8_e4m3 path.
        """
        if self.rotary_emb is None:
            return False
        # The fused kernel rotates by the 1-D forward_batch.positions; an MRoPE
        # model's image tokens and the text after them carry 3-axis positions.
        if isinstance(self.rotary_emb, MRotaryEmbedding):
            return False
        if self.current_attention_backend == "dsa":
            return (
                uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend)
                or uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_prefill_backend)
            ) and get_attn_backend().kv_cache_dtype == torch.float8_e4m3fn

        return (
            self.rotary_emb is not None
            and self.current_attention_backend in ("trtllm_mla", "cutedsl_mla")
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and get_attn_backend().data_type == torch.float8_e4m3fn
        )

    @eager_on_graph
    def _eager_bmm_attention(
        self,
        q_nope_t: torch.Tensor,
        w_kc: torch.Tensor,
        q_nope_out_buf: torch.Tensor,
        q_nope_out_view: torch.Tensor,
        k_nope: torch.Tensor,
        attn_output_buf: torch.Tensor,
        save_kv_cache: bool,
        q_pe: torch.Tensor,
        k_pe: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = None,
        llama_4_scaling: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
    ) -> None:
        torch.bmm(q_nope_t, w_kc, out=q_nope_out_buf)
        self.attn_mqa._eager_attention.run_eager(
            q_nope_out_view,
            k_nope,
            k_nope,
            attn_output_buf,
            save_kv_cache,
            q_rope=q_pe,
            k_rope=k_pe,
            cos_sin_cache=cos_sin_cache,
            is_neox=is_neox,
            llama_4_scaling=llama_4_scaling,
            topk_indices=topk_indices,
        )
