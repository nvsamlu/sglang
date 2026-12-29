"""Keep an EAGLE draft graph's padded rows out of its sparse MoE (campaign, DEP).

The target's decode / verify graphs bound MoE routing by ``num_token_non_padded``
under EP, so their padded rows route to no expert. The draft decode and draft
extend graphs left it unset (upstream "TODO(ch-wan)"): under DEP a padded draft
replay sent its padded rows, and an idle DP rank its whole fabricated batch,
through the draft layer's MoE dispatch, expert GEMMs and combine. Draft routing
is not recorded for EPLB (the NextN forward runs inside the recorder's
``disable_this_region``), so this is MoE work, not statistics.

With ``SGLANG_OPT_DRAFT_MOE_PAD_MASK`` on, each draft graph owns an int32 count
that its ForwardBatch carries as ``num_token_non_padded``; the replay writes the
rank's live rows (0 on an idle rank). ``ForwardBatch.moe_num_token_non_padded``
applies it only where the draft MoE routes a DP-local shard (an a2a backend), and
returns None for gathered inputs, as for the target. Limited to attention TP 1,
where a rank's rows need no attn-TP localization. Masked rows are padding, so a
live row's result is unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs


def make_draft_pad_mask(device) -> Optional[torch.Tensor]:
    """The count buffer for one draft graph runner, or None when off."""
    if not envs.SGLANG_OPT_DRAFT_MOE_PAD_MASK.get():
        return None
    from sglang.srt.model_executor.forward_batch_info import (
        enable_num_token_non_padded,
    )
    from sglang.srt.runtime_context import get_parallel

    if not enable_num_token_non_padded() or get_parallel().attn_tp_size != 1:
        return None
    return torch.zeros((1,), dtype=torch.int32, device=device)


def draft_live_rows(forward_batch, raw_rows: int) -> int:
    """A replay's live MoE rows: ``raw_rows``, or 0 for an idle DP rank."""
    mode = getattr(forward_batch, "_original_forward_mode", None)
    if (mode is not None and mode.is_idle()) or (
        forward_batch.forward_mode is not None and forward_batch.forward_mode.is_idle()
    ):
        return 0
    return max(int(raw_rows), 0)
