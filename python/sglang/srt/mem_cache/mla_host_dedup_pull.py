"""GPU-driven MLA host-dedup load-back (pfk-2): receivers pull layer rows from the owner's pool over NVLink.

The P2P CE transport moves each loaded layer owner -> slot ring -> peers under per-chunk CPU handshakes, all issued
from the scheduler thread before the forward can launch, so a host hit pays the whole CPU issue cost serially
(~37 ms at 143k tokens). Here every rank maps every peer's pool layer buffers once (CUDA IPC, or fabric handles for cuMemCreate pools), the owner releases a
per-transfer-layer flag after the layer's H2D on its h2d stream, and each receiver enqueues ONE pull kernel per layer
on the load stream (thread 0 acquires the owner's flag, then the CTAs copy rows owner_pool[owner_idx] ->
pool[idx]). The load is enqueued in a few ms and the forward's per-layer event waits overlap it. Bit-exact copies.

Owner row indices are published through a small IPC ring (one slot per load epoch, ``RING`` deep); the load stream's
fence on the previous forward bounds peer skew to well under one load, so a slot is never rewritten while read.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

RING = 4

# Built pullers of this process; the scheduler polls them (raise_if_failed) before a forward's KV is used.
LIVE: list = []


def raise_if_failed() -> None:
    for p in LIVE:
        p.raise_if_failed()


def _cu_wait_value32():
    """cuStreamWaitValue32 (GEQ, wrap-safe) from libcuda, or None."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    for name in ("cuStreamWaitValue32_v2", "cuStreamWaitValue32"):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            fn.restype = ctypes.c_int
            return fn
    return None

_FLAGS = 4096  # transfer-layer ids


_CU = None


class _CuVmm:
    """libcuda VMM entry points for pools that come from cuMemCreate (mooncake's NVLINK custom mem pool), which
    cudaIpcGetMemHandle refuses (error 1): those are shared through fabric handles instead."""

    FABRIC = 0x8  # CU_MEM_HANDLE_TYPE_FABRIC
    _sigs = {
        "cuMemGetAddressRange_v2": [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64],
        "cuMemRetainAllocationHandle": [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p],
        "cuMemExportToShareableHandle": [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64],
        "cuMemImportFromShareableHandle": [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_int],
        "cuMemAddressReserve": [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64
        ],
        "cuMemMap": [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64],
        "cuMemSetAccess": [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t],
        "cuMemUnmap": [ctypes.c_uint64, ctypes.c_size_t],
        "cuMemAddressFree": [ctypes.c_uint64, ctypes.c_size_t],
        "cuMemRelease": [ctypes.c_uint64],
    }

    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        for name, argtypes in self._sigs.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            setattr(self, name.replace("_v2", ""), fn)

    @staticmethod
    def check(err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"{op} failed: CUresult {err}")

    def export_fabric(self, ptr: int) -> bytes:
        h = ctypes.c_uint64()
        self.check(self.cuMemRetainAllocationHandle(ctypes.byref(h), ctypes.c_void_p(ptr)), "cuMemRetainAllocationHandle")
        try:
            fh = (ctypes.c_char * 64)()
            self.check(self.cuMemExportToShareableHandle(fh, h.value, self.FABRIC, 0), "cuMemExportToShareableHandle(fabric)")
        finally:
            self.cuMemRelease(h.value)
        return bytes(fh)

    def import_fabric(self, fh: bytes, size: int, device: int) -> tuple[int, int]:
        """Map a peer allocation (fabric handle, ``size`` bytes) read-write for ``device``: (va, generic handle)."""
        h = ctypes.c_uint64()
        buf = ctypes.create_string_buffer(fh, 64)
        self.check(self.cuMemImportFromShareableHandle(ctypes.byref(h), buf, self.FABRIC), "cuMemImportFromShareableHandle(fabric)")
        va = ctypes.c_uint64()
        try:
            self.check(self.cuMemAddressReserve(ctypes.byref(va), size, 0, 0, 0), "cuMemAddressReserve")
            try:
                self.check(self.cuMemMap(va.value, size, 0, h.value, 0), "cuMemMap")
                desc = (ctypes.c_int * 3)(1, device, 3)  # {DEVICE, id}, PROT_READWRITE
                err = self.cuMemSetAccess(va.value, size, desc, 1)
                if err != 0:
                    self.cuMemUnmap(va.value, size)
                    self.check(err, "cuMemSetAccess")
            except Exception:
                self.cuMemAddressFree(va.value, size)
                raise
        except Exception:
            self.cuMemRelease(h.value)
            raise
        return int(va.value), int(h.value)

    def unmap(self, va: int, size: int, h: int) -> None:
        self.cuMemUnmap(va, size)
        self.cuMemAddressFree(va, size)
        self.cuMemRelease(h)


_VMM: Optional[_CuVmm] = None


def _vmm() -> _CuVmm:
    global _VMM
    if _VMM is None:
        _VMM = _CuVmm()
    return _VMM


def _cu():
    return _vmm().cuMemGetAddressRange


def _ipc_export(rt, t: torch.Tensor) -> tuple:
    """How a peer maps the allocation holding ``t``: (kind, handle, allocation base, allocation bytes, offset of ``t``).

    ``ipc``: a cudaMalloc allocation (cudaIpcMemHandle). ``fabric``: a cuMemCreate allocation with a fabric handle
    (mooncake's NVLINK custom mem pool, SGLANG_MOONCAKE_CUSTOM_MEM_POOL), which cudaIpcGetMemHandle refuses."""
    from sglang.srt.mem_cache.mla_host_dedup_p2p import _CudaIpcHandle

    ptr = int(t.data_ptr())
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    err = _cu()(ctypes.byref(base), ctypes.byref(size), ptr)
    if err != 0:
        raise RuntimeError(f"cuMemGetAddressRange failed: {err}")
    h = _CudaIpcHandle()
    err = rt.cudaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(base.value))
    if err == 0:
        return "ipc", bytes(h), int(base.value), int(size.value), ptr - int(base.value)
    rt.cudaGetLastError()
    try:
        fh = _vmm().export_fabric(int(base.value))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"cudaIpcGetMemHandle failed: {err}; no fabric handle either ({exc})") from exc
    return "fabric", fh, int(base.value), int(size.value), ptr - int(base.value)


class MlaDedupPull:
    def __init__(self, broadcaster, rt, dedup_rank: int, dedup_size: int, device):
        self.b = broadcaster
        self.rt = rt
        self.rank = dedup_rank
        self.size = dedup_size
        self.device = device
        self.ctas = max(1, envs.SGLANG_MLA_DEDUP_PULL_CTAS.get())
        self.epoch = 0
        self.flags: Optional[torch.Tensor] = None
        self.ring: Optional[torch.Tensor] = None
        self.pring: Optional[torch.Tensor] = None
        self.peer: dict = {}  # key -> list[int ptr] per rank
        self._opened: dict[bytes, int] = {}
        self._mod = None
        self._cur = (None, None)
        self.timeout_ms = max(0, envs.SGLANG_MLA_DEDUP_PULL_TIMEOUT_MS.get())
        # The front-end wait cannot be bounded: only without the watchdog.
        self._wait = (
            _cu_wait_value32()
            if envs.SGLANG_MLA_DEDUP_PULL_STREAM_WAIT.get() and self.timeout_ms == 0
            else None
        )
        # Host-mapped (UVA) status the pull kernels write on a watchdog timeout: [tag, epoch, waited ms, flag].
        self.status = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self._fault = None
        fault = envs.SGLANG_MLA_DEDUP_PULL_FAULT.get()
        if fault:
            fl, fe = (int(x) for x in fault.split(":"))
            self._fault = (fl, fe)
        self.check_enabled = envs.SGLANG_MLA_DEDUP_PULL_CHECK.get()
        self.bufs: dict = {}

    # ------------------------------------------------------------------ build
    def _buffers(self) -> dict:
        """key -> (tensor, row_bytes) for every pool layer buffer the broadcaster moves."""
        b = self.b
        out = {}
        for layer_id in range(b.layer_num):
            t = b.device_pool.kv_buffer[layer_id]
            if t.numel() > 0:
                out[("kv", layer_id)] = t
        if b.idx_bufs is not None:
            for layer_id in sorted(b.owned_idx_layers):
                t = b.idx_bufs[layer_id]
                if t.numel() > 0:
                    out[("idx", layer_id)] = t
        for depth, pool in enumerate(b.packed_draft_device_pools):
            t = pool.kv_buffer[0]
            if t.numel() > 0:
                out[("dkv", depth)] = t
            ib = getattr(pool, "index_k_with_scale_buffer", None)
            skip = getattr(pool, "skip_topk_layers", None)
            if ib and ib[0].numel() > 0 and (skip is None or not skip[0]) and b.has_idx:
                out[("didx", depth)] = ib[0]
        return out

    @classmethod
    def try_build(cls, broadcaster, init_group, dedup_rank: int, dedup_size: int, device) -> Optional["MlaDedupPull"]:
        p2p = broadcaster.p2p_ce
        self = cls(broadcaster, p2p.rt, dedup_rank, dedup_size, device)
        ok = True
        err = None
        payload = None
        try:
            bufs = self._buffers()
            for key, t in bufs.items():
                rb = t[0].numel() * t.element_size() if t.dim() > 1 else t.element_size()
                if not t.is_contiguous() or rb % 16 != 0:
                    raise ValueError(f"pool buffer {key} not pullable (contiguous={t.is_contiguous()}, row_bytes={rb})")
            pool = broadcaster.device_pool
            page = max(1, getattr(pool, "page_size", 1))
            max_rows = int(pool.size) + page
            self.flags = torch.zeros(_FLAGS, dtype=torch.int32, device=device)
            self.ring = torch.zeros((RING, max_rows), dtype=torch.int64, device=device)
            self.pring = torch.zeros((RING, max_rows // page + 1), dtype=torch.int64, device=device)
            self.max_rows = max_rows
            self.row_bytes = {}
            exports = {}
            for key, t in bufs.items():
                self.row_bytes[key] = t[0].numel() * t.element_size()
                exports[key] = _ipc_export(self.rt, t)
            for key, t in (("flags", self.flags), ("ring", self.ring), ("pring", self.pring)):
                exports[key] = _ipc_export(self.rt, t)
            self.bufs = bufs
            local_ptrs = {key: int(t.data_ptr()) for key, t in bufs.items()}
            local_ptrs.update(flags=self.flags.data_ptr(), ring=self.ring.data_ptr(), pring=self.pring.data_ptr())
            payload = (exports, local_ptrs)
        except Exception as exc:  # noqa: BLE001
            ok, err = False, exc
            self.rt.cudaGetLastError()
        oks: list = [None] * dedup_size
        torch.distributed.all_gather_object(oks, ok, group=init_group)
        if not all(oks):
            logger.warning("MLA dedup pull: build refused (%s); keeping the P2P CE chain", err or "peer refused")
            return None
        alls: list = [None] * dedup_size
        torch.distributed.all_gather_object(alls, payload, group=init_group)
        try:
            dev = torch.device(device).index if device is not None else None
            if dev is None:
                dev = torch.cuda.current_device()
            for r, (exports, local_ptrs) in enumerate(alls):
                for key, (kind, handle, rbase, rsize, off) in exports.items():
                    if r == dedup_rank:
                        ptr = local_ptrs[key]
                    else:
                        opened = self._opened.get((r, rbase))
                        if opened is None:
                            if kind == "ipc":
                                from sglang.srt.mem_cache.mla_host_dedup_p2p import _CudaIpcHandle

                                raw = ctypes.c_void_p()
                                p2p._check(
                                    self.rt.cudaIpcOpenMemHandle(
                                        ctypes.byref(raw), _CudaIpcHandle.from_buffer_copy(handle), 1
                                    ),
                                    f"cudaIpcOpenMemHandle(pull peer={r})",
                                )
                                opened = ("ipc", int(raw.value), 0, 0)
                            else:
                                va, gh = _vmm().import_fabric(handle, rsize, dev)
                                opened = ("fabric", va, rsize, gh)
                            self._opened[(r, rbase)] = opened
                        ptr = opened[1] + off
                    self.peer.setdefault(key, [0] * dedup_size)[r] = ptr
            from sglang.kernels.jit.utils import load_jit

            self._mod = load_jit(
                "mla_dedup_pull",
                cuda_files=["communication/mla_dedup_pull.cuh"],
                cuda_wrappers=[("pull", "MlaDedupPull::pull"), ("signal", "MlaDedupPull::signal")],
            )
            ok = True
        except Exception as exc:  # noqa: BLE001
            ok, err = False, exc
            self.rt.cudaGetLastError()
        torch.distributed.all_gather_object(oks, ok, group=init_group)
        if not all(oks):
            logger.warning("MLA dedup pull: mapping failed (%s); keeping the P2P CE chain", err or "peer failed")
            self.destroy()
            return None
        logger.info(
            "MLA dedup pull ready: rank %d/%d, %d pool buffers mapped from %d peer allocations (%d fabric), "
            "%d CTAs/pull, stream wait-value %s, watchdog %d ms",
            dedup_rank, dedup_size, len(self.row_bytes), len(self._opened),
            sum(1 for o in self._opened.values() if o[0] == "fabric"), self.ctas, self._wait is not None,
            self.timeout_ms,
        )
        LIVE.append(self)
        return self

    def raise_if_failed(self) -> None:
        """Abort with a clear error if a pull of this rank timed out waiting for its owner (watchdog)."""
        tag = int(self.status[0])
        if tag == 0:
            return
        epoch, waited, flag = (int(x) for x in self.status[1:])
        layer = tag - 1
        raise RuntimeError(
            f"MLA dedup pull watchdog: rank {self.rank}/{self.size} waited {waited} ms "
            f"(SGLANG_MLA_DEDUP_PULL_TIMEOUT_MS={self.timeout_ms}) for the owner of transfer layer {layer} "
            f"(owner flag {flag}, load epoch {epoch}); the owner never released it, so this load's KV is invalid. "
            "Aborting instead of using it. Set SGLANG_MLA_DEDUP_PULL=0 to use the P2P CE chain."
        )

    # ------------------------------------------------------------------ per load
    def begin(self, prepared, stream) -> int:
        """Publish this rank's row indices for the load on ``stream`` (before any flag); return the epoch."""
        self.raise_if_failed()
        self.epoch += 1
        slot = self.epoch % RING
        indices, page_idx = prepared
        with torch.cuda.stream(stream):
            indices = indices.contiguous()
            n = indices.numel()
            if n > self.max_rows:
                raise RuntimeError(f"MLA dedup pull: {n} rows > ring capacity {self.max_rows}")
            self.ring[slot, :n].copy_(indices, non_blocking=True)
            if page_idx is not None:
                page_idx = page_idx.contiguous()
                self.pring[slot, : page_idx.numel()].copy_(page_idx, non_blocking=True)
        # The pull kernels read these (local destination rows) on the load stream.
        for t in (indices, page_idx):
            if t is not None:
                t.record_stream(stream)
        self._cur = (indices, page_idx)
        return self.epoch & 0x7FFFFFFF

    def signal(self, transfer_layer_id: int, epoch: int) -> None:
        """On the h2d stream, after this rank's H2D of ``transfer_layer_id``."""
        if transfer_layer_id >= _FLAGS:
            raise RuntimeError(f"MLA dedup pull: transfer layer {transfer_layer_id} >= {_FLAGS} flags")
        if self._fault is not None and self._fault == (transfer_layer_id, self.epoch):
            logger.warning(
                "MLA dedup pull FAULT INJECTION: rank %d skips the release of transfer layer %d on load epoch %d",
                self.rank, transfer_layer_id, self.epoch,
            )
            return
        self._mod.signal(self.flags, self.flags.data_ptr() + 4 * transfer_layer_id, epoch)

    def pull_layer(
        self,
        layer_id: int,
        transfer_layer_id: int,
        prepared,
        epoch: int,
        *,
        include_target_kv: bool,
        include_target_idx: bool,
        include_draft_kv_pools,
        include_draft_idx_pools,
    ) -> None:
        """On the load stream: pull every buffer of ``layer_id`` another rank owns."""
        b = self.b
        indices, page_idx = self._cur
        slot = self.epoch % RING
        me = self.rank
        descs = []

        # Whole pages move as one contiguous row (page_size token rows of a page are adjacent in the pool):
        # one owner index load per page instead of per token, so the pull is bandwidth- not latency-bound.
        page = max(1, getattr(b.device_pool, "page_size", 1))
        kv_by_page = page > 1 and page_idx is not None

        def add(key, owner, local_idx, ring_key, scale=1):
            if owner == me or key not in self.row_bytes:
                return
            rb = self.row_bytes[key] * scale
            ring_peer = self.peer[ring_key][owner]
            stride = (self.max_rows if ring_key == "ring" else self.pring.shape[1]) * 8
            descs.append(
                (
                    self.peer[key][me],
                    self.peer[key][owner],
                    ring_peer + slot * stride,
                    local_idx.data_ptr(),
                    self.peer["flags"][owner] + 4 * transfer_layer_id,
                    local_idx.numel(),
                    rb,
                )
            )

        if include_target_kv:
            if kv_by_page:
                add(("kv", layer_id), b.kv_owner_for_layer(layer_id), page_idx, "pring", page)
            else:
                add(("kv", layer_id), b.kv_owner_for_layer(layer_id), indices, "ring")
        if include_target_idx and page_idx is not None and ("idx", layer_id) in self.row_bytes:
            add(("idx", layer_id), b.idx_owner_for_layer(layer_id), page_idx, "pring")
        draft_map = getattr(b, "_draft_pools_by_layer", None)
        if draft_map:
            for depth, pool in draft_map.get(layer_id, ()):
                owner = b.draft_owner(depth)
                if include_draft_kv_pools is None or id(pool) in include_draft_kv_pools:
                    if kv_by_page:
                        add(("dkv", depth), owner, page_idx, "pring", page)
                    else:
                        add(("dkv", depth), owner, indices, "ring")
                if (include_draft_idx_pools is None or id(pool) in include_draft_idx_pools) and page_idx is not None:
                    add(("didx", depth), owner, page_idx, "pring")
        if descs and self._wait is not None:
            cu_stream = torch.cuda.current_stream(self.device).cuda_stream
            for flag in sorted({d[4] for d in descs}):
                err = self._wait(ctypes.c_void_p(cu_stream), flag, epoch, 0)  # CU_STREAM_WAIT_VALUE_GEQ
                if err != 0:
                    raise RuntimeError(f"cuStreamWaitValue32 failed: {err}")
        while descs:
            batch, descs = descs[:3], descs[3:]
            flat = []
            for d in batch:
                flat.extend(d)
            flat.extend([0] * (7 * (3 - len(batch))))
            rows = max(d[5] for d in batch)
            blocks = max(1, min(self.ctas, (rows + 15) // 16))
            self._mod.pull(
                self.flags, len(batch), epoch, blocks, self.timeout_ms * 1000000, self.status.data_ptr(),
                transfer_layer_id + 1, *flat,
            )

    def check(self, stream) -> None:
        """Debug (SGLANG_MLA_DEDUP_PULL_CHECK=1), after a whole load: log an order-sensitive digest of this rank's pool
        rows for the loaded tokens, per buffer kind. The owner wrote its layers by H2D, the others by pull; every rank
        holds the same rows, so all ranks must log identical digests for an epoch (compare the log lines offline)."""
        indices, page_idx = self._cur
        page = max(1, getattr(self.b.device_pool, "page_size", 1))
        kv_by_page = page > 1 and page_idx is not None
        stream.synchronize()
        kinds: dict = {}
        with torch.cuda.stream(stream):
            for n, (key, t) in enumerate(sorted(self.bufs.items(), key=lambda kv: (kv[0][0], kv[0][1]))):
                rb = self.row_bytes[key]
                if key[0] in ("kv", "dkv"):
                    idx, rb = (page_idx, rb * page) if kv_by_page else (indices, rb)
                else:
                    idx = page_idx
                if idx is None or idx.numel() == 0:
                    continue
                flat = t.view(-1).view(torch.uint8)
                nrows = flat.numel() // rb
                m = flat[: nrows * rb].view(nrows, rb).view(torch.int32)
                rs = m.index_select(0, idx.to(m.device)).to(torch.int64).sum(dim=1) % 1000003
                pos = torch.arange(1, rs.numel() + 1, device=rs.device, dtype=torch.int64)
                dg = int((rs * pos).sum().item()) % 2305843009213693951
                acc = kinds.get(key[0], 0)
                kinds[key[0]] = (acc * 1000003 + dg + n) % 2305843009213693951
        logger.info(
            "MLA dedup pull check epoch=%d rank=%d rows=%d %s",
            self.epoch, self.rank, indices.numel(), " ".join(f"{k}={v:016x}" for k, v in sorted(kinds.items())),
        )

    def destroy(self) -> None:
        if self in LIVE:
            LIVE.remove(self)
        for kind, va, size, gh in self._opened.values():
            try:
                if kind == "ipc":
                    self.rt.cudaIpcCloseMemHandle(ctypes.c_void_p(va))
                else:
                    _vmm().unmap(va, size, gh)
            except Exception:  # noqa: BLE001
                pass
        self._opened.clear()
