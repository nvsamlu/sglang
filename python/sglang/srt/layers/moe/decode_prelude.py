"""A seam at the start of a MoE decoder layer's decode or verify step.

``moe_decode_prelude`` runs right after the layer's attention boundary has read
its input, before attention, with the pre-attention residual ``h`` [R, H] that
the boundary's fused add materialized. It does nothing here; a plugin hooks it
through ``HookRegistry`` (``sglang.srt.layers.moe.decode_prelude.moe_decode_prelude``)
to start work for this layer's MoE ahead of attention, e.g. a router
prediction from ``h`` and an L2 prefetch of the experts it predicts. The hook
reads the layer's own tensors (``layer.mlp.gate``, ``layer.mlp.experts``,
``layer.post_attention_layernorm``) and must not change ``h`` or any state the
stock forward reads: the step's result has to stay bit-identical.

It is called only with SGLANG_MOE_DECODE_PRELUDE=1, only for sparse (MoE) layers in decode, idle or target-verify
steps, so prefill and dense layers never reach it; a captured decode graph
records whatever the hook launches at capture, so the hook decides at capture
time (rows, TP/EP layout) whether to launch anything.
"""

from typing import Any

import torch

from sglang.srt.environ import envs

# Read once: a captured decode graph records whatever the seam launched.
ENABLED = envs.SGLANG_MOE_DECODE_PRELUDE.get()


def moe_decode_prelude(layer: Any, residual: torch.Tensor, forward_batch: Any) -> None:
    return None


def applies(layer: Any, forward_batch: Any) -> bool:
    if not ENABLED:
        return False
    mode = forward_batch.forward_mode
    return bool(getattr(layer, "is_layer_sparse", False)) and (
        mode.is_decode_or_idle() or mode.is_target_verify()
    )
