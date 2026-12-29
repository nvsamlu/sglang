"""dftd A2A: the TP LM head's logits all-to-all as one Lamport push over the
group's NVLink push plane, fused with the unstack and the FP32 cast.

``push_row_all_to_all`` returns None (the caller keeps NCCL) when the group has no
push plane (world size above the custom all-reduce's 16, no multicast-capable
symmetric workspace) or one source block does not fit a push slot. Every rank of
the group sees the same shapes, so every rank takes the same branch.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_logged = set()


_MODULES = {}


def _jit_module(world_size: int):
    mod = _MODULES.get(world_size)
    if mod is not None:
        return mod
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit

    flag = "true" if is_arch_support_pdl() else "false"
    mod = load_jit(
        "dftd_a2a",
        flag,
        f"world{world_size}",
        cuda_files=["distributed/dftd_a2a.cuh"],
        cuda_wrappers=[("run", f"DftdA2A<{flag}>::run<{world_size}>")],
    )
    _MODULES[world_size] = mod
    return mod


def _push_gather(group, shard_width: int):
    """The NVLink vocab gather of the group (shares the group's push plane)."""
    from sglang.srt.distributed.device_communicators.vocab_exchange import (
        vocab_gather_for,
    )
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        NVLinkVocabGather,
    )

    gather = vocab_gather_for(
        group, local_width=shard_width, dtype=torch.bfloat16, slot_rows=0
    )
    return gather if isinstance(gather, NVLinkVocabGather) else None


_BROKEN = False


def prebuild(group, shard_width: int) -> bool:
    """Request the shard-width lease (before the workspaces are finalized) and build
    the kernel now, so a build failure turns the A2A bit into NCCL at startup instead
    of failing a graph capture later."""
    global _BROKEN
    if _push_gather(group, shard_width) is None:
        return False
    try:
        _jit_module(group.world_size)
    except Exception as e:  # noqa: BLE001
        _BROKEN = True
        logger.warning(f"dftd A2A: kernel build failed, A2A stays on NCCL: {e!r}")
        return False
    logger.info(f"dftd A2A: kernel built for world {group.world_size}")
    return True


def push_row_all_to_all(
    group,
    local_logits: torch.Tensor,
    *,
    local_rows: int,
    vocab_size: int,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    world = group.world_size
    if (
        _BROKEN
        or local_logits.dtype != torch.bfloat16
        or local_logits.dim() != 2
        or local_logits.shape[0] != local_rows * world
        or local_logits.shape[1] % 8 != 0
        or not local_logits.is_cuda
    ):
        return None
    shard = local_logits.shape[1]
    gather = _push_gather(group, shard)
    if gather is None:
        return None
    if local_rows * shard * 2 > gather.slot_bytes:
        key = ("slot", world, local_rows, shard)
        if key not in _logged:
            _logged.add(key)
            logger.info(
                f"dftd A2A: {local_rows} rows x {shard} > push slot {gather.slot_bytes} B: NCCL"
            )
        return None
    if out is None or out.stride(1) != 1 or out.stride(0) % 4 or out.data_ptr() % 16:
        out = torch.empty(
            (local_rows, vocab_size), dtype=torch.float32, device=local_logits.device
        )
    send = local_logits.contiguous()
    _jit_module(world).run(gather.comm, send, out)
    key = ("on", world, shard)
    if key not in _logged:
        _logged.add(key)
        logger.info(
            f"dftd A2A: push all-to-all on, world {world}, shard {shard}, slot {gather.slot_bytes} B"
        )
    return out
