"""Non-blocking EPLB placement transitions (SGLANG_EPLB_NONBLOCKING=1, default off; eplb-1).

The stock rebalance (EPLBManager.rebalance) runs inside one forward-pass hook on the forward stream: a host-synced
dump, per-layer Python P2P planning and NCCL batch_isend_irecv for every MoE layer, then a device synchronize. At DEP16
that stalls every rank 0.64-0.89 s. This module moves expert weights without stalling the decode:

* Transport: each EP rank owns one fabric-exportable VMM "inbox" holding ``num_local`` slots of every per-expert
  parameter of one MoE layer. Every peer's inbox is mapped read-write here, so moving an expert is a plain
  cudaMemcpyAsync (copy engines, no SMs) from a live weight slot into the destination rank's inbox. Copy engines
  cannot starve or deadlock against persistent (1 CTA/SM) kernels such as MegaMoE.
* Transition, one owner MoE layer at a time, driven once per target forward pass from the EPLB hook on every rank:
  - LEVEL = min over EP ranks of the local progress level (a 4-int gloo all-reduce on the EP CPU group, only while a
    transition runs). Local level: 0 no plan, 1 plan ready, 2k+2 push(k) done, 2k+3 swap(k) done.
  - push(k) (side stream, copy engines) is issued when LEVEL >= 2k+1: every rank finished swap(k-1), so every inbox
    is free again.
  - swap(k) is enqueued on the forward stream between two forward passes when LEVEL >= 2k+2 (every push into every
    inbox finished): inbox -> live weight slots for the changed local slots, then the dispatch-map rows of layer k and
    of the layers that share its experts (glm_loop alias pairs).
  - Every rank takes each decision at the same forward pass (it depends only on LEVEL), so weights and maps agree
    across ranks at every forward. CUDA graphs read the weights and maps in place, so nothing is recaptured.
* Placement-only (0 redundant experts): every placement is a permutation of physical slots per layer.

Nothing here runs unless SGLANG_EPLB_NONBLOCKING=1. No trap/eval/exec.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_ALIGN = 1 << 16  # byte alignment of each parameter region inside an inbox
_PASS_CLOCK_RING = 2048


def _tensor_at(pointer: int, nbytes: int, shape, dtype, device_id: int) -> torch.Tensor:
    """Non-owning tensor over ``nbytes`` of device memory at ``pointer``."""
    device = torch.device("cuda", device_id)
    storage = torch._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    return torch.empty(0, dtype=dtype, device=device).set_(storage, 0, tuple(shape))


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


# ----------------------------------------------------------------------------------------------------------------
# Transport
# ----------------------------------------------------------------------------------------------------------------


class ExpertInbox:
    """One fabric-exportable VMM inbox per EP rank: ``num_local`` slots of every per-expert parameter.

    ``views[r][j]`` is rank r's inbox for parameter j, shape ``(num_local, *per_expert_shape_j)``, mapped here.
    """

    def __init__(
        self,
        param_specs: Sequence[Tuple[Tuple[int, ...], torch.dtype]],
        num_local: int,
        cpu_group,
        rank: int,
        world_size: int,
        device_id: int,
    ):
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            check_drv,
            exchange_shareable_handles,
            get_device_granularity,
            import_peer_handle,
            make_device_allocation_prop,
        )

        self.param_specs = [(tuple(s), d) for s, d in param_specs]
        self.num_local = num_local
        self.rank = rank
        self.world_size = world_size
        self.device_id = device_id
        self.offsets: List[int] = []
        self.param_nbytes: List[int] = []
        off = 0
        for shape, dtype in self.param_specs:
            off = _align_up(off, _ALIGN)
            self.offsets.append(off)
            nbytes = num_local * math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
            self.param_nbytes.append(nbytes)
            off += nbytes
        granularity = get_device_granularity(device_id)
        self.size = _align_up(max(off, 1), granularity)
        self._prop = make_device_allocation_prop(device_id)
        self._reservations: List = []
        self._imported: List = []  # imported peer allocation handles (released after unmapping)
        self._check_drv = check_drv

        local = VmmReservation(self.size, self._prop, device_id, alignment=granularity)
        self._reservations.append(local)
        handle = local.map(0, self.size, retain_handle=True)
        use_fabric, peer_handles = exchange_shareable_handles(
            [handle], cpu_group, rank, world_size
        )
        self.use_fabric = use_fabric
        bases: Dict[int, int] = {rank: local.base}
        try:
            for peer in range(world_size):
                if peer == rank:
                    continue
                h = peer_handles[(peer, 0)]
                imported = import_peer_handle(
                    h if use_fabric else None,
                    None if use_fabric else h,
                    use_fabric=use_fabric,
                    peer_rank=peer,
                )
                self._imported.append(imported)
                res = VmmReservation(self.size, self._prop, device_id, alignment=granularity)
                self._reservations.append(res)
                res.map_existing(0, self.size, imported)
                bases[peer] = res.base
        finally:
            if not use_fabric:
                import os

                for fd in peer_handles.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        self.views: List[List[torch.Tensor]] = []
        for peer in range(world_size):
            per_param = []
            for (shape, dtype), o, nb in zip(self.param_specs, self.offsets, self.param_nbytes):
                per_param.append(
                    _tensor_at(bases[peer] + o, nb, (num_local, *shape), dtype, device_id)
                )
            self.views.append(per_param)

    def release(self) -> None:
        self.views = []
        from cuda.bindings import driver as cuda

        for res in reversed(self._reservations):
            res.close()
        self._reservations = []
        for h in self._imported:
            self._check_drv(cuda.cuMemRelease(h), "cuMemRelease(eplb inbox peer)")
        self._imported = []


# ----------------------------------------------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class LayerMove:
    owner_layer: int
    rows: Tuple[int, ...]  # map rows switched with this layer: the owner and the layers sharing its experts
    pushes: List[Tuple[int, int, int]]  # this rank's (src local slot, dst rank, dst local slot)
    recv_runs: List[Tuple[int, int]]  # [a, b) runs of this rank's local slots that change
    num_moved: int  # slots that change in this layer over all ranks


def _runs(sorted_slots: Sequence[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for s in sorted_slots:
        if out and out[-1][1] == s:
            out[-1] = (out[-1][0], s + 1)
        else:
            out.append((s, s + 1))
    return out


def plan_transition(
    old_p2l: np.ndarray,
    new_p2l: np.ndarray,
    owner_layers: Sequence[int],
    sharing_of: Dict[int, Sequence[int]],
    num_local: int,
    rank: int,
) -> List[LayerMove]:
    """Moves turning placement ``old_p2l`` into ``new_p2l`` ([layers, physical], permutations per layer).

    Every rank computes the same layer list (same maps), so the per-layer steps line up across ranks.
    """
    num_physical = old_p2l.shape[1]
    ident = np.arange(num_physical)
    moves: List[LayerMove] = []
    for layer in owner_layers:
        old = old_p2l[layer]
        new = new_p2l[layer]
        rows = (layer, *sorted(sharing_of.get(layer, ())))
        for r in rows[1:]:
            if not np.array_equal(new_p2l[r], new):
                raise ValueError(f"layer {r} shares layer {layer}'s experts but gets another placement")
        if np.array_equal(old, new):
            continue
        if not (np.array_equal(np.sort(old), ident) and np.array_equal(np.sort(new), ident)):
            raise ValueError(f"layer {layer}: non-blocking EPLB needs a permutation (0 redundant experts)")
        old_l2p = np.empty(num_physical, dtype=np.int64)
        old_l2p[old] = ident
        src = old_l2p[new]  # physical slot that holds new[p] today
        changed = np.nonzero(src != ident)[0]
        pushes = [
            (int(src[p] % num_local), int(p // num_local), int(p % num_local))
            for p in changed
            if src[p] // num_local == rank
        ]
        recv = sorted(int(p % num_local) for p in changed if p // num_local == rank)
        moves.append(
            LayerMove(
                owner_layer=int(layer),
                rows=tuple(int(r) for r in rows),
                pushes=pushes,
                recv_runs=_runs(recv),
                num_moved=int(changed.size),
            )
        )
    return moves


# ----------------------------------------------------------------------------------------------------------------
# Metadata rows
# ----------------------------------------------------------------------------------------------------------------


class MetadataRows:
    """Row-wise, stream-ordered updates of the live ExpertLocationMetadata from a CPU-built target.

    Device rows are copied from pinned host staging with non_blocking copies on the current (forward) stream, so no
    host sync drains the overlap pipeline; CPU twins are written at issue time. The target is built vectorized on CPU
    for placement-only metadata (0 redundant experts: one physical slot per logical expert, so the static dispatch
    map is l2p for every rank), which is what ExpertLocationMetadata._init_raw gives there (checked once at start-up by
    ``self_check``) without its per-(layer, expert) Python fallback loop (~10^4 iterations) on the scheduler thread.
    ``build_target`` / ``prepare`` touch no device and no runtime context, so they may run on a helper thread.
    """

    _DEVICE_FIELDS = (
        "physical_to_logical_map",
        "logical_to_all_physical_map",
        "logical_to_all_physical_map_num_valid",
        "logical_to_rank_dispatch_physical_map",
    )
    _CPU_FIELDS = ("physical_to_logical_map_cpu", "logical_to_all_physical_map_cpu")

    def __init__(self, meta):
        self.meta = meta
        self._staging: Dict[str, torch.Tensor] = {}
        self._shape: Dict[str, Tuple[torch.Size, torch.dtype]] = {}
        for name in self._DEVICE_FIELDS + self._CPU_FIELDS:
            t = getattr(meta, name)
            if t is not None:
                self._shape[name] = (t.shape, t.dtype)
        for name in self._DEVICE_FIELDS:
            t = getattr(meta, name)
            if t is not None:
                self._staging[name] = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        self._capacity = meta.logical_to_all_physical_map.shape[-1]
        self._target: Optional[Dict[str, torch.Tensor]] = None

    def current_p2l(self) -> np.ndarray:
        return self.meta.physical_to_logical_map_cpu.numpy().astype(np.int64, copy=True)

    def num_layers(self) -> int:
        return self.meta.physical_to_logical_map.shape[0]

    def build_target(self, new_p2l: np.ndarray) -> Dict[str, torch.Tensor]:
        p2l = torch.from_numpy(np.ascontiguousarray(new_p2l, dtype=np.int64))
        num_layers, num_physical = p2l.shape
        l2p = torch.empty_like(p2l)
        l2p.scatter_(1, p2l, torch.arange(num_physical, dtype=torch.int64).expand(num_layers, -1))
        l2ap = torch.full((num_layers, num_physical, self._capacity), -1, dtype=torch.int64)
        l2ap[..., 0] = l2p
        full = {
            "physical_to_logical_map": p2l,
            "physical_to_logical_map_cpu": p2l,
            "logical_to_all_physical_map": l2ap,
            "logical_to_all_physical_map_cpu": l2ap,
            "logical_to_all_physical_map_num_valid": (l2ap != -1).sum(-1),
            "logical_to_rank_dispatch_physical_map": l2p,
        }
        out = {}
        for name, (shape, dtype) in self._shape.items():
            t = full[name].to(dtype)
            assert t.shape == shape, (name, tuple(t.shape), tuple(shape))
            out[name] = t
        return out

    def self_check(self, seed: int = 12345) -> Optional[str]:
        """Compare build_target with ExpertLocationMetadata._init_raw for a seeded permutation of every row (main
        thread, start-up only). Returns None if equal, else what differs."""
        from sglang.srt.eplb.expert_location import ExpertLocationMetadata

        meta = self.meta
        cur = self.current_p2l()
        rng = np.random.default_rng(seed)
        new = np.stack([rng.permutation(cur.shape[1]) for _ in range(cur.shape[0])])
        mine = self.build_target(new)
        p2l = torch.from_numpy(new)
        l2p = torch.empty_like(p2l)
        l2p.scatter_(1, p2l, torch.arange(p2l.shape[1], dtype=torch.int64).expand(p2l.shape[0], -1))
        ref = ExpertLocationMetadata._init_raw(
            ep_size=meta.ep_size,
            physical_to_logical_map=p2l,
            logical_to_all_physical_map=l2p[..., None],
            physical_capacity=self._capacity,
        )
        bad = []
        for name, t in mine.items():
            r = getattr(ref, name)
            if r is None or not torch.equal(r.cpu().to(t.dtype), t):
                bad.append(name)
        return ", ".join(bad) if bad else None

    def prepare(self, new_p2l: np.ndarray, rows: Sequence[int]) -> None:
        """Build the target metadata on CPU and stage the rows that will change (no device work)."""
        target = self.build_target(new_p2l)
        for name, stage in self._staging.items():
            src = target[name]
            for r in rows:
                stage[r].copy_(src[r])
        self._target = target

    def apply(self, rows: Sequence[int]) -> None:
        """Enqueue the device row copies on the current stream; write the CPU twins now."""
        meta, target = self.meta, self._target
        for name, stage in self._staging.items():
            dst = getattr(meta, name)
            for r in rows:
                dst[r].copy_(stage[r], non_blocking=True)
        for name in self._CPU_FIELDS:
            dst = getattr(meta, name)
            if dst is None:
                continue
            for r in rows:
                dst[r].copy_(target[name][r])
        # MegaGate's cached int32 copies are not aliases of the fields: refresh their rows in place (device-side).
        for algorithm, (to_physical_map, logical_count) in getattr(meta, "_mega_gate_maps", {}).items():
            for r in rows:
                if algorithm == "static":
                    to_physical_map[r, :, 0].copy_(meta.logical_to_rank_dispatch_physical_map[r])
                else:
                    to_physical_map[r].copy_(meta.logical_to_all_physical_map[r])
                    logical_count[r].copy_(meta.logical_to_all_physical_map_num_valid[r])


# ----------------------------------------------------------------------------------------------------------------
# Per-pass GPU clock (stall measurement)
# ----------------------------------------------------------------------------------------------------------------


class PassClock:
    """Records one timing event per forward pass on the forward stream (ring), so per-pass GPU wall times around a
    transition can be read once the events completed. Also keeps host inter-pass intervals."""

    def __init__(self, size: int = _PASS_CLOCK_RING):
        self.size = size
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(size)]
        self.host = [0.0] * size
        self.extend = [False] * size  # the pass carried prefill tokens (on any DP rank)
        self.n = 0  # passes recorded

    def tick(self, stream, extend: bool = False) -> int:
        i = self.n % self.size
        self.events[i].record(stream)
        self.host[i] = time.perf_counter()
        self.extend[i] = extend
        self.n += 1
        return self.n - 1

    def is_extend(self, p: int) -> bool:
        return self.extend[p % self.size]

    def gpu_ms(self, first: int, last: int) -> Optional[List[float]]:
        """GPU ms between consecutive passes first..last (pass ids); None if out of the ring or not complete."""
        if first < 1 or last >= self.n or self.n - first > self.size - 1 or last < first:
            return None
        if not self.events[last % self.size].query():
            return None
        out = []
        for p in range(first, last + 1):
            out.append(self.events[(p - 1) % self.size].elapsed_time(self.events[p % self.size]))
        return out

    def host_ms(self, first: int, last: int) -> List[float]:
        return [
            (self.host[p % self.size] - self.host[(p - 1) % self.size]) * 1e3
            for p in range(max(first, 1), last + 1)
            if self.n - p < self.size
        ]


def _pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


# ----------------------------------------------------------------------------------------------------------------
# The transition machine
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class _Transition:
    epoch: int
    kind: str
    start_pass: int
    t_start: float
    target_fn: Callable[[], Optional[np.ndarray]]  # returns the target p2l once ready (polled), else None
    plan: Optional[List[LayerMove]] = None
    new_p2l: Optional[np.ndarray] = None
    pushed: int = 0
    swapped: int = 0
    push_events: List[torch.cuda.Event] = field(default_factory=list)
    swap_events: List[torch.cuda.Event] = field(default_factory=list)
    push_starts: List[torch.cuda.Event] = field(default_factory=list)
    swap_starts: List[torch.cuda.Event] = field(default_factory=list)
    done_level: int = 0
    passes: int = 0
    ar_ms: List[float] = field(default_factory=list)
    hook_ms: List[float] = field(default_factory=list)
    push_issue_ms: List[float] = field(default_factory=list)
    swap_issue_ms: List[float] = field(default_factory=list)
    plan_ms: float = 0.0
    plan_pass: int = -1
    plan_thread: Optional[threading.Thread] = None
    plan_result: Optional[tuple] = None
    plan_error: Optional[BaseException] = None
    end_pass: int = -1
    t_end: float = 0.0


def _dense_block(shape: Sequence[int], stride: Sequence[int]) -> bool:
    """True if a tensor of this shape/stride covers exactly prod(shape) consecutive elements (any dim order)."""
    expect = 1
    for st, sz in sorted((st, sz) for sz, st in zip(shape, stride) if sz != 1):
        if st != expect:
            return False
        expect *= sz
    return True


def _slot_view(t: torch.Tensor, num_local: int, layer: int) -> torch.Tensor:
    """``t`` ([num_local, ...], one dense block per expert slot) as a contiguous [num_local, n] alias of its memory."""
    n = math.prod(t.shape[1:])
    if (
        t.shape[0] != num_local
        or (num_local > 1 and t.stride(0) != n)
        or not _dense_block(t.shape[1:], t.stride()[1:])
    ):
        raise ValueError(
            f"layer {layer}: expert param {tuple(t.shape)} strides {tuple(t.stride())} is not one dense block per slot"
        )
    if t.is_contiguous():
        return t.view(num_local, n)
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(
        t.untyped_storage(), t.storage_offset(), (num_local, n), (n, 1)
    )


class NonBlockingRebalancer:
    """Drives non-blocking placement transitions; call ``on_pass()`` once per target forward pass on every EP rank
    (with the forward stream current), ``request(kind, ...)`` at the same pass on every rank."""

    def __init__(
        self,
        *,
        weights_of_layer: Dict[int, List[torch.Tensor]],
        owner_layers: Sequence[int],
        sharing_of: Dict[int, Sequence[int]],
        rows: MetadataRows,
        cpu_group,
        rank: int,
        world_size: int,
        num_local: int,
        device_id: int,
        inbox: Optional[ExpertInbox] = None,
        log_prefix: str = "[EPLB-NB]",
        verbose: bool = True,
    ):
        self.owner_layers = sorted(owner_layers)
        self.sharing_of = {k: tuple(v) for k, v in sharing_of.items()}
        self.rows = rows
        self.cpu_group = cpu_group
        self.rank = rank
        self.world_size = world_size
        self.num_local = num_local
        self.device_id = device_id
        self.log_prefix = log_prefix
        self.verbose = verbose
        self.weights_of_layer, self.param_layouts = self.raw_weights(weights_of_layer, self.owner_layers, num_local)
        self.param_specs = [(tuple(t.shape[1:]), t.dtype) for t in self.weights_of_layer[self.owner_layers[0]]]
        self.inbox = inbox or ExpertInbox(
            self.param_specs, num_local, cpu_group, rank, world_size, device_id
        )
        self.side_stream = torch.cuda.Stream(device=torch.device("cuda", device_id))
        self.clock = PassClock()
        self.active: Optional[_Transition] = None
        self.pending: Optional[Tuple[str, Callable[[], Callable[[], Optional[np.ndarray]]]]] = None
        self.epoch = 0
        self.history: List[dict] = []
        self._report_due: List[Tuple[int, _Transition]] = []
        self._ar_buf = torch.zeros(6, dtype=torch.int64)

    @staticmethod
    def raw_weights(weights_of_layer, owner_layers, num_local: int):
        """Moves are raw per-slot byte copies: every expert param is taken as [num_local, n] over its own storage, which
        needs each expert's slot to be one dense block (stride(0) == n; the inner layout may be permuted, e.g. an
        MN-major scale copy) and the same layout on every layer (and rank). Raises if not. No collectives."""
        out: Dict[int, List[torch.Tensor]] = {}
        signature = None
        for layer in owner_layers:
            raw, sig = [], []
            for t in weights_of_layer[layer]:
                raw.append(_slot_view(t, num_local, layer))
                sig.append((tuple(t.shape[1:]), tuple(t.stride()[1:]), t.dtype))
            if signature is None:
                signature = sig
            elif sig != signature:
                raise ValueError(f"layer {layer}: expert params differ from layer {owner_layers[0]}'s")
            out[layer] = raw
        return out, signature

    def inbox_slot_bytes(self) -> int:
        return sum(nb // self.num_local for nb in self.inbox.param_nbytes)

    # ------------------------------------------------------------------ requests

    def request(self, kind: str, begin: Callable[[], Callable[[], Optional[np.ndarray]]]) -> None:
        """Queue a transition. ``begin()`` runs at the start pass (forward stream current) and returns a poll function
        giving the target p2l once ready. Must be called at the same pass on every rank."""
        if self.pending is not None:
            logger.warning(f"{self.log_prefix} replacing pending request {self.pending[0]} with {kind}")
        self.pending = (kind, begin)

    @property
    def busy(self) -> bool:
        return self.active is not None or self.pending is not None

    # ------------------------------------------------------------------ per pass

    def on_pass(self, extend: bool = False) -> None:
        stream = torch.cuda.current_stream(torch.device("cuda", self.device_id))
        pass_id = self.clock.tick(stream, extend)
        head = self._report_due[0] if self._report_due else None
        try:
            self._maybe_report(pass_id)
        except Exception as e:  # stats only (no collective in there): a reporting bug must not take the server down
            if self._report_due and self._report_due[0] is head:
                self._report_due.pop(0)
            logger.warning(f"{self.log_prefix} transition stats report failed and was dropped: {e!r}")
        if self.active is None:
            if self.pending is None:
                return
            kind, begin = self.pending
            self.pending = None
            self.epoch += 1
            t0 = time.perf_counter()
            target_fn = begin()
            self.active = _Transition(
                epoch=self.epoch, kind=kind, start_pass=pass_id, t_start=t0, target_fn=target_fn
            )
        self._advance(stream, pass_id)

    def _local_level(self, tr: _Transition) -> int:
        if tr.plan is None:
            return 0
        level = max(tr.done_level, 1)
        while True:
            k, odd = divmod(level - 1, 2)  # level 1 -> next is push(0); level 2 -> next is swap(0)
            if k >= len(tr.plan):
                break
            if odd == 0:
                if k < len(tr.push_events) and tr.push_events[k].query():
                    level = 2 * k + 2
                    continue
                break
            if k < len(tr.swap_events) and tr.swap_events[k].query():
                level = 2 * k + 3
                continue
            break
        tr.done_level = level
        return level

    def _advance(self, stream, pass_id: int) -> None:
        tr = self.active
        t_hook = time.perf_counter()
        tr.passes += 1
        if tr.plan is None:
            # Target placement, plan and staging run on a helper thread (pure CPU, no device, no runtime context), so
            # no single forward pass carries their ~10-100 ms; LEVEL stays 0 on every rank until all have a plan.
            if tr.plan_thread is None:
                target = tr.target_fn()
                if target is not None:
                    current = self.rows.current_p2l()
                    tr.plan_thread = threading.Thread(
                        target=self._build_plan, args=(tr, target, current), name="eplb-nb-plan", daemon=True
                    )
                    tr.plan_thread.start()
            elif not tr.plan_thread.is_alive():
                if tr.plan_error is not None:
                    raise RuntimeError(f"{self.log_prefix} planning failed") from tr.plan_error
                tr.new_p2l, tr.plan, tr.plan_ms = tr.plan_result
                tr.plan_pass = pass_id
        local = self._local_level(tr)
        buf = self._ar_buf
        buf[0], buf[1], buf[2], buf[3] = local, -local, tr.epoch, -tr.epoch
        buf[4], buf[5] = tr.passes, -tr.passes
        t0 = time.perf_counter()
        dist.all_reduce(buf, op=dist.ReduceOp.MIN, group=self.cpu_group)
        tr.ar_ms.append((time.perf_counter() - t0) * 1e3)
        level, epoch_min, epoch_max = int(buf[0]), int(buf[2]), -int(buf[3])
        if epoch_min != epoch_max or int(buf[4]) != -int(buf[5]):
            # A rank started this transition at another forward pass: its swaps would land between other passes
            # than its peers', so the expert maps would disagree for a pass. Never continue.
            raise RuntimeError(
                f"{self.log_prefix} EP ranks out of step: epoch {epoch_min}..{epoch_max}, "
                f"transition pass {int(buf[4])}..{-int(buf[5])}"
            )
        if tr.plan is not None:
            num = len(tr.plan)
            k = tr.swapped
            if k < num and tr.pushed > k and level >= 2 * k + 2:
                self._issue_swap(tr, k, stream)
            k = tr.pushed
            if k < num and level >= 2 * k + 1:
                self._issue_push(tr, k, stream)
            if level >= 2 * num + 1:
                self._finish(tr, pass_id)
        tr.hook_ms.append((time.perf_counter() - t_hook) * 1e3)

    def _build_plan(self, tr: _Transition, target, current: np.ndarray) -> None:
        try:
            t0 = time.perf_counter()
            new_p2l = np.asarray(target() if callable(target) else target, dtype=np.int64)
            plan = plan_transition(
                current, new_p2l, self.owner_layers, self.sharing_of, self.num_local, self.rank
            )
            self.rows.prepare(new_p2l, [r for m in plan for r in m.rows])
            tr.plan_result = (new_p2l, plan, (time.perf_counter() - t0) * 1e3)
        except BaseException as e:  # noqa: BLE001 (re-raised on the scheduler thread)
            tr.plan_error = e

    def _issue_push(self, tr: _Transition, k: int, stream) -> None:
        t0 = time.perf_counter()
        move = tr.plan[k]
        weights = self.weights_of_layer[move.owner_layer]
        ready = torch.cuda.Event()
        ready.record(stream)
        ev = torch.cuda.Event(enable_timing=True)
        start = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.side_stream):
            self.side_stream.wait_event(ready)
            start.record(self.side_stream)
            for src_slot, dst_rank, dst_slot in move.pushes:
                dst = self.inbox.views[dst_rank]
                for j, w in enumerate(weights):
                    dst[j][dst_slot].copy_(w[src_slot])
            ev.record(self.side_stream)
        tr.push_events.append(ev)
        tr.push_starts.append(start)
        tr.pushed += 1
        tr.push_issue_ms.append((time.perf_counter() - t0) * 1e3)

    def _issue_swap(self, tr: _Transition, k: int, stream) -> None:
        t0 = time.perf_counter()
        move = tr.plan[k]
        weights = self.weights_of_layer[move.owner_layer]
        mine = self.inbox.views[self.rank]
        start = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for a, b in move.recv_runs:
            for j, w in enumerate(weights):
                w[a:b].copy_(mine[j][a:b])
        self.rows.apply(move.rows)
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        tr.swap_events.append(ev)
        tr.swap_starts.append(start)
        tr.swapped += 1
        tr.swap_issue_ms.append((time.perf_counter() - t0) * 1e3)

    def _finish(self, tr: _Transition, pass_id: int) -> None:
        tr.end_pass = pass_id
        tr.t_end = time.perf_counter()
        self.active = None
        self._report_due.append((pass_id + 4, tr))
        self.on_transition_done(tr)

    def on_transition_done(self, tr: _Transition) -> None:  # hook for the engine adapter
        pass

    # ------------------------------------------------------------------ reporting

    def _maybe_report(self, pass_id: int) -> None:
        if not self._report_due:
            return
        due, tr = self._report_due[0]
        if pass_id < due:
            return
        pre = max(1, tr.start_pass - 200)
        gpu = self.clock.gpu_ms(pre, tr.end_pass + 2)
        if gpu is None and pass_id < due + 64:
            return  # events not complete yet
        self._report_due.pop(0)
        rec = self._summary(tr, gpu, pre)
        self.history.append(rec)
        if self.verbose:
            logger.info(f"{self.log_prefix} {rec}")

    def _summary(self, tr: _Transition, gpu: Optional[List[float]], pre: int) -> dict:
        n_pre = tr.start_pass - pre
        moved = sum(m.num_moved for m in (tr.plan or []))
        out = {
            "epoch": tr.epoch,
            "kind": tr.kind,
            "layers": len(tr.plan or []),
            "moved_slots": moved,
            "passes": tr.end_pass - tr.start_pass + 1,
            "wall_s": round(tr.t_end - tr.t_start, 3),
            "plan_ms": round(tr.plan_ms, 2),
            "plan_after_passes": tr.plan_pass - tr.start_pass,
            "ar_ms_mean": round(float(np.mean(tr.ar_ms)), 3) if tr.ar_ms else None,
            "ar_ms_max": round(max(tr.ar_ms), 3) if tr.ar_ms else None,
            "hook_ms_max": round(max(tr.hook_ms), 3) if tr.hook_ms else None,
            "push_issue_ms_max": round(max(tr.push_issue_ms), 3) if tr.push_issue_ms else None,
            "swap_issue_ms_max": round(max(tr.swap_issue_ms), 3) if tr.swap_issue_ms else None,
        }
        push_gpu = [a.elapsed_time(b) for a, b in zip(tr.push_starts, tr.push_events)]
        swap_gpu = [a.elapsed_time(b) for a, b in zip(tr.swap_starts, tr.swap_events)]
        moved_local = sum(len(m.pushes) for m in (tr.plan or []))
        out["push_gpu_ms_p50"] = round(_pct(push_gpu, 50), 3)
        out["push_gpu_ms_max"] = round(max(push_gpu), 3) if push_gpu else None
        out["push_GBps"] = (
            round(moved_local * self.inbox_slot_bytes() / (sum(push_gpu) * 1e-3) / 1e9, 1)
            if push_gpu and sum(push_gpu) > 0
            else None
        )
        out["swap_gpu_ms_p50"] = round(_pct(swap_gpu, 50), 3)
        out["swap_gpu_ms_max"] = round(max(swap_gpu), 3) if swap_gpu else None
        host = self.clock.host_ms(pre + 1, tr.end_pass + 2)
        host_pre, host_tr = host[: max(n_pre - 1, 0)], host[max(n_pre - 1, 0):]
        out["host_ms_pre_p50"] = round(_pct(host_pre, 50), 3)
        out["host_ms_pre_max"] = round(max(host_pre), 3) if host_pre else None
        out["host_ms_tr_p50"] = round(_pct(host_tr, 50), 3)
        out["host_ms_tr_max"] = round(max(host_tr), 3) if host_tr else None
        out["host_ms_tr_sum_excess"] = round(sum(host_tr) - _pct(host_pre, 50) * len(host_tr), 2) if host_pre else None
        # the 3 longest host inter-pass times of the transition: (pass offset from its start, ms)
        out["host_ms_tr_top"] = sorted(
            ((i, round(v, 2)) for i, v in enumerate(host_tr)), key=lambda x: -x[1]
        )[:3]
        if gpu is not None:
            # decode-only view: pass p's interval (event p-1 -> event p) holds forward p (and a swap issued at p-1);
            # passes whose forward carried prefill tokens are left out (their length is the prefill's, not ours)
            dec = [i for i in range(len(gpu)) if not self.clock.is_extend(pre + i)]
            d_pre = [gpu[i] for i in dec if i < n_pre]
            d_tr = [gpu[i] for i in dec if i >= n_pre]
            out["n_extend_pre"] = n_pre - len(d_pre)
            out["n_extend_tr"] = (len(gpu) - n_pre) - len(d_tr)
            if d_pre and d_tr:
                d50 = _pct(d_pre, 50)
                out["dec_gpu_ms_pre_p50"] = round(d50, 3)
                out["dec_gpu_ms_pre_max"] = round(max(d_pre), 3)
                out["dec_gpu_ms_tr_p50"] = round(_pct(d_tr, 50), 3)
                out["dec_gpu_ms_tr_max"] = round(max(d_tr), 3)
                out["dec_step_stall_ms"] = round(max(d_tr) - d50, 3)
                out["dec_pre_max_minus_p50"] = round(max(d_pre) - d50, 3)
                out["dec_gpu_ms_tr_sum_excess"] = round(sum(d_tr) - d50 * len(d_tr), 2)
                out["dec_gpu_ms_tr_top"] = sorted(
                    ((i - n_pre, round(gpu[i], 2)) for i in dec if i >= n_pre), key=lambda x: -x[1]
                )[:3]
            g_pre, g_tr = gpu[:n_pre], gpu[n_pre:]
            p50 = _pct(g_pre, 50)
            out["gpu_ms_pre_p50"] = round(p50, 3)
            out["gpu_ms_pre_max"] = round(max(g_pre), 3) if g_pre else None
            out["gpu_ms_tr_p50"] = round(_pct(g_tr, 50), 3)
            out["gpu_ms_tr_max"] = round(max(g_tr), 3) if g_tr else None
            out["gpu_ms_tr_sum_excess"] = round(sum(g_tr) - p50 * len(g_tr), 2) if g_pre else None
            out["max_step_stall_ms"] = round(max(g_tr) - p50, 3) if g_tr and g_pre else None
            out["gpu_ms_tr_top"] = sorted(((i, round(v, 2)) for i, v in enumerate(g_tr)), key=lambda x: -x[1])[:3]
        return out


# ----------------------------------------------------------------------------------------------------------------
# Engine adapter (EPLBManager)
# ----------------------------------------------------------------------------------------------------------------


class EngineNonBlockingEPLB:
    """Binds NonBlockingRebalancer to the live engine: target placements from the live recorder (as the stock
    rebalance computes them), trivial, the saved last recorder placement, or a seeded permutation (tests)."""

    KIND_TRIVIAL, KIND_RECORDER, KIND_SAVED = 0, 1, 2  # >= 100: seeded random permutation (exactness / fuzz tests)

    def __init__(self, nb: NonBlockingRebalancer, *, model_config, meta, stats_path: str = ""):
        from sglang.srt.eplb import eplb_algorithms
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
        from sglang.srt.runtime_context import get_exec, get_parallel

        self.nb = nb
        self.model_config = model_config
        self.meta = meta
        # Placement inputs resolved here (main thread): _placement runs on the plan thread, without runtime context.
        cfg = ModelConfigForExpertLocation.from_model_config(model_config)
        nnodes = get_parallel().nnodes
        self._placement_args = dict(
            shared_layers=cfg.shared_layers,
            num_groups=cfg.num_groups,
            num_nodes=nnodes,
            algorithm=eplb_algorithms.compute_algorithm(
                raw_algorithm=get_exec().moe.eplb_algorithm, num_groups=cfg.num_groups, num_nodes=nnodes
            ),
        )
        self.saved: Optional[np.ndarray] = None
        self.stats_path = stats_path
        nb.on_transition_done = self._on_done
        nb_report = nb._maybe_report

        def _report_and_dump(pass_id: int) -> None:
            before = len(nb.history)
            nb_report(pass_id)
            if len(nb.history) > before and self.stats_path and nb.rank == 0:
                import json

                try:
                    with open(self.stats_path, "a") as f:
                        for rec in nb.history[before:]:
                            f.write(json.dumps({"t": time.time(), **rec}) + "\n")
                except OSError:
                    logger.warning("[EPLB-NB] cannot write %s", self.stats_path, exc_info=True)

        nb._maybe_report = _report_and_dump

    # ---------------------------------------------------------------- construction

    @classmethod
    def create(cls, *, model, model_config, owner_of_shared_layer: Dict[int, int]):
        from sglang.srt.environ import envs
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.runtime_context import get_exec, get_parallel
        from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok

        moe = get_exec().moe
        meta = get_global_expert_location_metadata()
        refuse = None
        if meta is None:
            refuse = "no expert location metadata"
        elif moe.ep_num_redundant_experts != 0 or meta.num_physical_experts != meta.num_logical_experts:
            refuse = "redundant experts (placement-only transitions need a permutation)"
        elif moe.ep_dispatch_algorithm not in ("static", "dynamic"):
            refuse = f"ep_dispatch_algorithm={moe.ep_dispatch_algorithm}"
        elif getattr(moe, "elastic_ep_backend", None):
            refuse = "elastic EP"
        else:
            from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

            try:
                assert_weight_cache_inactive("non-blocking EPLB")
            except RuntimeError:
                refuse = "weight cache active (weights shared with a daemon)"
        if refuse is not None:
            logger.warning("[EPLB-NB] SGLANG_EPLB_NONBLOCKING refused (%s); the stock rebalance stays", refuse)
            return None
        group = get_parallel().moe_ep_group
        ep_rank, ep_size = group.rank_in_group, group.world_size
        weights = model.routed_experts_weights_of_layer
        owners = sorted(layer for layer in weights if layer not in owner_of_shared_layer)
        sharing_of: Dict[int, List[int]] = {}
        for layer, owner in owner_of_shared_layer.items():
            sharing_of.setdefault(owner, []).append(layer)
        nb, ok, rows = None, True, None
        t0 = time.perf_counter()
        # 1. local checks (no collectives), then one vote, so no rank enters the inbox exchange alone
        try:
            if ep_size != meta.ep_size:
                raise ValueError(f"EP group size {ep_size} != metadata ep_size {meta.ep_size}")
            rows = MetadataRows(meta)
            bad = rows.self_check()
            if bad is not None:
                raise ValueError(f"vectorized target metadata != _init_raw for: {bad}")
            NonBlockingRebalancer.raw_weights(
                {layer: list(weights[layer]) for layer in owners}, owners, meta.num_local_physical_experts
            )
        except Exception:
            logger.warning("[EPLB-NB] setup checks failed", exc_info=True)
            ok = False
        if not all_ranks_ok(group.cpu_group, ok):
            logger.warning("[EPLB-NB] refused on some EP rank; the stock rebalance stays")
            return None
        # 2. the inbox (collective handle exchange, then local imports), then a second vote
        try:
            nb = NonBlockingRebalancer(
                weights_of_layer={layer: list(weights[layer]) for layer in owners},
                owner_layers=owners,
                sharing_of=sharing_of,
                rows=rows,
                cpu_group=group.cpu_group,
                rank=ep_rank,
                world_size=ep_size,
                num_local=meta.num_local_physical_experts,
                device_id=torch.cuda.current_device(),
                verbose=ep_rank == 0,
            )
        except Exception:
            logger.warning("[EPLB-NB] setup failed", exc_info=True)
            ok = False
        ok = all_ranks_ok(group.cpu_group, ok)
        if not ok:
            if nb is not None:
                nb.inbox.release()
            logger.warning("[EPLB-NB] refused on some EP rank; the stock rebalance stays")
            return None
        # The recorder placement all-reduces its window counts on the recorder's group (None = WORLD, NCCL): create
        # that communicator now (all ranks are here), not lazily inside the first transition.
        from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

        acc = getattr(get_global_expert_distribution_recorder(), "_accumulator", None)
        if acc is not None and hasattr(acc, "_global_physical_count_of_buffered_step"):
            warm = torch.zeros(1, dtype=torch.int64, device=torch.cuda.current_device())
            dist.all_reduce(warm, group=acc._communication_group)
            torch.cuda.synchronize()
        else:
            logger.warning("[EPLB-NB] no stat recorder window: recorder placements (eplb_nb_place=1) will fail")
        logger.info(
            "[EPLB-NB] ready: %d owner MoE layers (+%d sharing), %d local experts, %d params/expert, inbox %.1f MB "
            "(%s), setup %.2f s",
            len(owners),
            len(owner_of_shared_layer),
            meta.num_local_physical_experts,
            len(nb.param_specs),
            nb.inbox.size / 2**20,
            "FABRIC" if nb.inbox.use_fabric else "POSIX fd",
            time.perf_counter() - t0,
        )
        return cls(
            nb,
            model_config=model_config,
            meta=meta,
            stats_path=envs.SGLANG_EPLB_NONBLOCKING_STATS.get(),
        )

    # ---------------------------------------------------------------- per pass / requests

    def on_pass(self, extend: bool = False) -> None:
        self.nb.on_pass(extend)

    @property
    def busy(self) -> bool:
        return self.nb.busy

    def request(self, value: int) -> None:
        value = int(value)
        if value == self.KIND_RECORDER:
            self.nb.request("recorder", self._begin_recorder)
        elif value == self.KIND_TRIVIAL:
            self.nb.request("trivial", lambda: (lambda: self._trivial()))
        elif value == self.KIND_SAVED:
            self.nb.request("saved", lambda: (lambda: self._saved_or_current()))
        elif value >= 100:
            self.nb.request(f"perm{value}", lambda: (lambda: self._seeded(value)))
        else:
            raise ValueError(f"unknown non-blocking EPLB request {value}")

    def _on_done(self, tr) -> None:
        if tr.kind == "recorder":
            self.saved = tr.new_p2l
        # Counts recorded while layers switched maps one by one would be attributed with the final map: drop them.
        from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

        get_global_expert_distribution_recorder()._reset()

    # ---------------------------------------------------------------- targets

    def _current(self) -> np.ndarray:
        return self.nb.rows.current_p2l()

    def _trivial(self) -> np.ndarray:
        cur = self._current()
        return np.tile(np.arange(cur.shape[1], dtype=np.int64), (cur.shape[0], 1))

    def _saved_or_current(self) -> np.ndarray:
        return self.saved.copy() if self.saved is not None else self._current()

    def _seeded(self, seed: int) -> np.ndarray:
        cur = self._current()
        out = cur.copy()
        rng = np.random.default_rng(seed)
        for layer in self.nb.owner_layers:
            out[layer] = rng.permutation(cur.shape[1])
            for r in self.nb.sharing_of.get(layer, ()):
                out[r] = out[layer]
        return out

    def _begin_recorder(self):
        """At the start pass, on the forward stream: window counts -> logical [layers, experts], summed over the
        window BEFORE the all-reduce (210 KB, not the 211 MB window), copied to pinned host behind an event."""
        from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

        rec = get_global_expert_distribution_recorder()
        acc = rec._accumulator
        meta = self.meta
        window = acc._global_physical_count_of_buffered_step.get_all()
        phys = window.sum(0, dtype=torch.int64)
        logical = torch.zeros(
            (phys.shape[0], meta.num_logical_experts), dtype=torch.int64, device=phys.device
        )
        logical.scatter_add_(1, meta.physical_to_logical_map.to(torch.int64), phys)
        dist.all_reduce(logical, group=acc._communication_group)
        host = torch.empty(logical.shape, dtype=torch.int64, pin_memory=True)
        host.copy_(logical, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        rec._reset()

        def poll():
            if not ev.query():
                return None
            counts = host.numpy().copy()
            return lambda: self._placement(counts)  # computed on the plan thread

        return poll

    def _placement(self, logical_count: np.ndarray) -> np.ndarray:
        """The stock rebalance's placement (ExpertLocationMetadata.init_by_eplb, non-elastic) on CPU only; no runtime
        context (runs on the plan thread)."""
        from sglang.srt.eplb import eplb_algorithms
        from sglang.srt.eplb.expert_location import _copy_owner_rows, _fold_shared_layer_counts

        meta, pa = self.meta, self._placement_args
        folded = _fold_shared_layer_counts(
            logical_count=torch.from_numpy(logical_count)[None], shared_layers=pa["shared_layers"]
        )
        p2l, _, _ = eplb_algorithms.rebalance_experts(
            tokens_per_expert=folded,
            num_physical_experts=meta.num_physical_experts,
            num_local_physical_experts=meta.num_local_physical_experts,
            num_groups=pa["num_groups"],
            num_nodes=pa["num_nodes"],
            algorithm=pa["algorithm"],
        )
        p2l = _copy_owner_rows(per_layer=p2l, shared_layers=pa["shared_layers"])
        return p2l.cpu().numpy().astype(np.int64)
