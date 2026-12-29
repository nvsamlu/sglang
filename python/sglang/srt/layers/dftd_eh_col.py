"""dftd EHCOL (SGLANG_DFTD bit 128): the NextN draft's eh_proj column-parallel under
attention DP.

Stock DEP replicates eh_proj ([H, 2H] BF16, 151 MB for GLM-5.4) and every rank reads
all of it for its own few draft rows (~26-30 us per draft step). On the equal-padded
layout (CUDA-graph bucket, or equal eager counts) every rank instead:

  1. all-gathers the [R, 2H] eh inputs on the dftd plane -> [W * R, 2H] rank-major,
  2. multiplies them by its H / W output rows of the unchanged weight (a contiguous
     view, no copy): [W * R, 2H] x [2H, H / W] -> [W * R, H / W],
  3. returns block j to rank j with the plane's Lamport all-to-all (BF16 out):
     [R, H] = this rank's rows over every column shard.

Each output element is the same K = 2H dot product as stock; only the GEMM's tiling
(accumulation order) may differ (Q2). The decision depends only on state every rank
shares (flags, shapes, the global token counts), so all ranks take the same path.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_logged: set = set()


def _rows_if_equal_padded(rows: int, world: int, forward_batch) -> bool:
    counts_cpu = getattr(forward_batch, "global_num_tokens_cpu", None)
    if counts_cpu is not None:
        try:
            counts = [int(c) for c in counts_cpu]
        except (TypeError, ValueError):
            return False
        return len(counts) == world and all(c == rows for c in counts)
    if getattr(forward_batch, "global_num_tokens_gpu", None) is None:
        return False
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # Only a captured (or replaying) graph pads every rank to one bucket.
    if not (get_is_capture_mode() or torch.cuda.is_current_stream_capturing()):
        return False
    return getattr(forward_batch, "global_dp_buffer_len", None) == rows * world


def eh_col_forward(
    weight: torch.Tensor, eh_input: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """[R, 2H] -> [R, H] BF16, or None (stock path) where EHCOL does not apply."""
    from sglang.srt.utils import dftd_flags

    if not dftd_flags.on(dftd_flags.EHCOL):
        return None
    from sglang.srt.distributed.device_communicators import dftd_plane
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    if (
        par.attn_tp_size != 1
        or par.attn_cp_size != 1
        or par.tp_size <= 1
        or par.attn_dp_size != par.tp_size
        or eh_input.dim() != 2
        or eh_input.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not eh_input.is_cuda
    ):
        return None
    group = par.tp_group
    plane = dftd_plane.get(group)
    if plane is None:
        return None
    world = group.world_size
    rows, k = eh_input.shape
    n = weight.shape[0]
    if rows == 0 or n % world or (n // world) % 8 or k % 8 or weight.shape[1] != k:
        return None
    shard = n // world
    if rows * k * 2 > plane.slot_bytes or rows * shard * 2 > plane.slot_bytes:
        return None
    if not _rows_if_equal_padded(rows, world, forward_batch):
        return None
    # cuBLAS runs M = 4 (DEP4, one row per rank) ~1.7x slower than M = 8 at this shape
    # (dftd-ut4: 19.5 vs 13.9 us for the whole EHCOL), so the GEMM runs on >= 8 rows;
    # the rows past W * R are scratch whose results are dropped.
    wr = world * rows
    gathered = plane.ag(eh_input, min_rows=8)
    if gathered is None:  # cannot happen after the fit checks (same shapes on every rank)
        raise RuntimeError("dftd EHCOL: plane all-gather refused a fitting block")
    r = plane.rank
    parts = torch.nn.functional.linear(gathered, weight[r * shard : (r + 1) * shard])
    if parts.shape[0] != wr:
        parts = parts[:wr]
    out = plane.a2a_bf16(parts, local_rows=rows)
    if out is None:
        raise RuntimeError("dftd EHCOL: plane all-to-all refused a fitting block")
    if dftd_flags.on(dftd_flags.SELFTEST):
        stock = torch.nn.functional.linear(eh_input, weight)
        dftd_flags.selftest_accumulate(out, stock, key="eh")
    key = (world, rows)
    if key not in _logged:
        _logged.add(key)
        logger.info(
            f"dftd EHCOL: eh_proj column-parallel on the dftd plane, world {world}, "
            f"rows {rows}, shard {shard} x {k}"
        )
    return out
