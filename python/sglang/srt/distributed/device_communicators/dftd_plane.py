"""dftd plane: an own Lamport push plane (torch symmetric memory) for the TP LM head
all-to-all path under attention DP, where the group's shared push plane does not
exist (custom all-reduce v2 stops at 16 ranks, e.g. DEP32), or where the P32 bit
forces it (A/Bs on narrow groups). Hosts two exact collectives (kernels in
kernels/jit/csrc/distributed/dftd_plane.cuh):

  ag(local [R, H])                      -> [W * R, H] rank-major
  a2a(shard logits [W * R, S], out)     -> this rank's [R, V] FP32 (fused unstack + cast)
  a2a_bf16(parts [W * R, S])            -> this rank's [R, W * S] BF16 (EHCOL eh_proj)

Built collectively (every rank, same order) before graph capture by
``logits_processor.prebuild_dftd_gathers``; ``get(group)`` is None when not built.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_PLANES: dict = {}
_MODULES: dict = {}


def _module(world: int):
    mod = _MODULES.get(world)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit

        flag = "true" if is_arch_support_pdl() else "false"
        mod = load_jit(
            "dftd_plane",
            flag,
            f"world{world}",
            cuda_files=["distributed/dftd_plane.cuh"],
            cuda_wrappers=[
                ("ag", f"DftdPlane<{flag}>::ag<{world}>"),
                ("a2a", f"DftdPlane<{flag}>::a2a<{world}>"),
                ("a2a_bf16", f"DftdPlane<{flag}>::a2a_bf16<{world}>"),
            ],
        )
        _MODULES[world] = mod
    return mod


class DftdPlane:
    def __init__(self, group, slot_bytes: int) -> None:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.world_size = int(group.world_size)
        self.slot_bytes = int((slot_bytes + 255) // 256 * 256)
        dev = torch.device("cuda", torch.cuda.current_device())
        total = 2 * self.world_size * self.slot_bytes
        with torch.inference_mode(False), torch.no_grad():
            buf = symm_mem.empty((total,), dtype=torch.uint8, device=dev)
        hdl = symm_mem.rendezvous(buf, group=group.device_group)
        if int(hdl.rank) != int(group.rank_in_group):
            raise RuntimeError(f"symm rank {hdl.rank} != group rank {group.rank_in_group}")
        buf.zero_()
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        self.rank = int(hdl.rank)
        self.peers = torch.tensor([int(p) for p in hdl.buffer_ptrs], dtype=torch.int64)
        # the AG stores through the multicast VA (one store reaches every rank) when
        # SGLANG_DFTD_PLANE_MC is 1, or auto (default) at >= 8 ranks; else unicast
        mc = int(getattr(hdl, "multicast_ptr", 0) or 0)
        mode = os.environ.get("SGLANG_DFTD_PLANE_MC", "auto")
        use_mc = mode == "1" or (mode == "auto" and self.world_size >= 8)
        self.mc = mc if use_mc else 0
        self.counter = torch.zeros(1, dtype=torch.int64, device=dev)
        self.num_blocks = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        self._buf, self._hdl = buf, hdl
        self._mod = _module(self.world_size)
        self._logged = set()

    def ag(self, local: torch.Tensor, min_rows: int = 0) -> Optional[torch.Tensor]:
        """[R, H] -> [W * R, H] rank-major; with min_rows > W * R the returned buffer has
        min_rows rows, the rows past W * R uninitialized (a consumer whose rows are
        independent, e.g. a GEMM, may run on them and drop their results)."""
        rows, width = local.shape
        if (
            local.dtype != torch.bfloat16
            or width % 8
            or rows * width * 2 > self.slot_bytes
        ):
            return None
        local = local.contiguous()
        if local.data_ptr() % 16:
            local = local.clone()
        wr = self.world_size * rows
        out = torch.empty((max(wr, min_rows), width), dtype=local.dtype, device=local.device)
        self._mod.ag(
            self.peers, self.counter, self.mc, self.slot_bytes, self.rank,
            self.num_blocks, local, out[:wr] if out.shape[0] != wr else out,
        )
        return out

    def a2a(
        self, local_logits: torch.Tensor, *, local_rows: int, vocab_size: int,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        w = self.world_size
        if (
            local_logits.dtype != torch.bfloat16
            or local_logits.dim() != 2
            or local_logits.shape[0] != local_rows * w
            or local_logits.shape[1] % 4  # 16-byte vectors at % 8, else 8-byte (DEP64)
            or local_rows * local_logits.shape[1] * 2 > self.slot_bytes
        ):
            return None
        if out is None or out.stride(1) != 1 or out.stride(0) % 4 or out.data_ptr() % 16:
            out = torch.empty(
                (local_rows, vocab_size), dtype=torch.float32, device=local_logits.device
            )
        send = local_logits.contiguous()
        if send.data_ptr() % 16:
            send = send.clone()
        self._mod.a2a(
            self.peers, self.counter, self.mc, self.slot_bytes, self.rank,
            self.num_blocks, send, out,
        )
        return out


    def a2a_bf16(self, parts: torch.Tensor, *, local_rows: int) -> Optional[torch.Tensor]:
        """Column-shard outputs [W * R, S] (rank-major row blocks) -> this rank's
        [R, W * S] BF16 rows (EHCOL)."""
        w = self.world_size
        if (
            parts.dtype != torch.bfloat16
            or parts.dim() != 2
            or parts.shape[0] != local_rows * w
            or parts.shape[1] % 8
            or local_rows * parts.shape[1] * 2 > self.slot_bytes
        ):
            return None
        send = parts.contiguous()
        if send.data_ptr() % 16:
            send = send.clone()
        out = torch.empty(
            (local_rows, w * parts.shape[1]), dtype=torch.bfloat16, device=parts.device
        )
        self._mod.a2a_bf16(
            self.peers, self.counter, self.mc, self.slot_bytes, self.rank,
            self.num_blocks, send, out,
        )
        return out


def get(group) -> Optional[DftdPlane]:
    return _PLANES.get(group.unique_name)


def prebuild(group, slot_bytes: int) -> bool:
    """Collective; every rank, same order, before graph capture. Failure -> None."""
    if group.unique_name in _PLANES:
        return _PLANES[group.unique_name] is not None
    plane = None
    try:
        plane = DftdPlane(group, slot_bytes)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"dftd plane on {group.unique_name}: off ({e!r})")
    _PLANES[group.unique_name] = plane
    if plane is not None:
        logger.info(
            f"dftd plane on {group.unique_name}: world {plane.world_size}, slot "
            f"{plane.slot_bytes >> 10} KB, multicast {'on' if plane.mc else 'off'}"
        )
    return plane is not None
