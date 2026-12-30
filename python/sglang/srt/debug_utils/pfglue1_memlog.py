"""pfglue-1 diagnostic, DEFAULT OFF: per-forward GPU memory accounting of the prefill transient.

Nothing here runs unless SGLANG_PFGLUE1_MEMLOG=1. No numerics change: it only reads allocator counters, resets the
peak counters before each logged forward and (rank 0, opt-in) records the caching allocator's history.

  SGLANG_PFGLUE1_MEMLOG=1              log 'pfglue1 memlog fwd ...' after every eligible forward on every TP rank
                                       (target and draft runners): allocated / reserved before, after and peak,
                                       driver free, non-torch bytes (total - free - reserved), allocator retries,
                                       OOMs and cudaMalloc / cudaFree counts.
  SGLANG_PFGLUE1_MEMLOG_MIN_TOKENS=N   eligible when the forward has >= N tokens (default 1024) ...
  SGLANG_PFGLUE1_MEMLOG_MIN_SEQ=S      ... or a sequence >= S tokens (default 16384).
  SGLANG_PFGLUE1_MEMLOG_POOLS=K        every K logged forwards, and whenever reserved moved by >= 256 MiB, add a
                                       'pfglue1 memlog pools' line: segments per allocator pool (default pool, the
                                       DSA MQA-logits MemPool, the largest other pools). 0 = never. Default 1.
                                       Skipped on tp rank 0 when MEMSNAP_DIR is set (its dumps carry the summary).
  SGLANG_PFGLUE1_MEMSNAP_DIR=PATH      tp rank 0, target runner only: record the allocator history (alloc stacks,
                                       python frames) from the first forward with a sequence >= MEMSNAP_START_SEQ
                                       (default 262144) and append one JSON summary to PATH/memsnap_r0.jsonl at
                                       each MEMSNAP_AT sequence threshold (default 393216,524288,655360,786432,
                                       917504), whenever peak reserved passed the last dump by >= 1 GiB, and at
                                       MEMSNAP_MAX_DUMPS (default 12) at most. MEMSNAP_ENTRIES (default 200000).

Engagement (campaign ENGAGEMENT RULE): one 'pfglue1 memlog engaged' line per runner, one 'pfglue1 memsnap engaged'
line on the recording rank, and one 'declined (<reason>)' line per distinct reason.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

_GIB = float(1 << 30)
_ON = os.environ.get("SGLANG_PFGLUE1_MEMLOG", "0") not in ("", "0")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


_MIN_TOKENS = _env_int("SGLANG_PFGLUE1_MEMLOG_MIN_TOKENS", 1024)
_MIN_SEQ = _env_int("SGLANG_PFGLUE1_MEMLOG_MIN_SEQ", 16384)
_POOLS_EVERY = _env_int("SGLANG_PFGLUE1_MEMLOG_POOLS", 1)
_SNAP_DIR = os.environ.get("SGLANG_PFGLUE1_MEMSNAP_DIR", "")
_SNAP_START = _env_int("SGLANG_PFGLUE1_MEMSNAP_START_SEQ", 262144)
_SNAP_AT = sorted(
    int(x)
    for x in os.environ.get(
        "SGLANG_PFGLUE1_MEMSNAP_AT", "393216,524288,655360,786432,917504"
    ).split(",")
    if x.strip()
)
_SNAP_MAX = _env_int("SGLANG_PFGLUE1_MEMSNAP_MAX_DUMPS", 12)
_SNAP_ENTRIES = _env_int("SGLANG_PFGLUE1_MEMSNAP_ENTRIES", 200000)

_declined: set = set()
_engaged: set = set()
_state: Dict[str, Any] = {
    "n": 0,
    "last_pool_resv": None,
    "snap_on": False,
    "snap_failed": False,
    "snap_dumps": 0,
    "snap_next": 0,
    "snap_last_resv_peak": 0,
    "snap_last_time_us": 0,
    "stats0": None,
}


def _decline(reason: str) -> None:
    if reason not in _declined:
        _declined.add(reason)
        logger.info("pfglue1 memlog declined (%s)", reason)


def _rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().tp_rank)
    except Exception:  # noqa: BLE001
        return -1


def _batch_shape(fb) -> tuple:
    ntok = 0
    ids = getattr(fb, "input_ids", None)
    if ids is not None:
        try:
            ntok = int(ids.shape[0])
        except Exception:  # noqa: BLE001
            ntok = 0
    seq = getattr(fb, "seq_lens_cpu", None)
    maxseq = int(seq.max()) if seq is not None and seq.numel() else 0
    pre = getattr(fb, "extend_prefix_lens_cpu", None)
    maxpre = int(max(pre)) if pre else 0
    bs = int(getattr(fb, "batch_size", 0) or 0)
    return ntok, bs, maxseq, maxpre


def _stats() -> Dict[str, int]:
    s = torch.cuda.memory_stats()
    return {
        "retries": int(s.get("num_alloc_retries", 0)),
        "ooms": int(s.get("num_ooms", 0)),
        "mallocs": int(s.get("num_device_alloc", 0)),
        "frees": int(s.get("num_device_free", 0)),
    }


def _logits_pool_id():
    try:
        from sglang.srt.layers.attention import mqa_logits_utils as m

        ent = m._MQA_LOGITS_SCRATCH_POOLS.get(torch.cuda.current_device())
        if ent is None:
            return None
        return tuple(getattr(ent[0], "id", ()) or ()) or None
    except Exception:  # noqa: BLE001
        return None


def _pool_summary(segments: List[dict]) -> Dict[str, Any]:
    lid = _logits_pool_id()
    pools: Dict[tuple, List[int]] = {}
    for sg in segments:
        pid = tuple(sg.get("segment_pool_id", (0, 0)) or (0, 0))
        tot = int(sg.get("total_size", 0))
        act = int(sg.get("allocated_size", 0))
        big_free = 0
        for b in sg.get("blocks", ()):
            if b.get("state") == "inactive":
                big_free = max(big_free, int(b.get("size", 0)))
        p = pools.setdefault(pid, [0, 0, 0, 0])
        p[0] += 1
        p[1] += tot
        p[2] += act
        p[3] = max(p[3], big_free)

    def fmt(pid, v):
        return {"pool": list(pid), "segs": v[0], "total_gib": round(v[1] / _GIB, 3),
                "alloc_gib": round(v[2] / _GIB, 3), "cached_free_gib": round((v[1] - v[2]) / _GIB, 3),
                "max_free_block_mib": round(v[3] / (1 << 20), 1)}

    out: Dict[str, Any] = {}
    dflt = pools.pop((0, 0), None)
    if dflt is not None:
        out["default"] = fmt((0, 0), dflt)
    if lid is not None and lid in pools:
        out["mqa_logits"] = fmt(lid, pools.pop(lid))
    rest = sorted(pools.items(), key=lambda kv: -kv[1][1])
    out["other_top"] = [fmt(k, v) for k, v in rest[:3]]
    out["other_n"] = len(rest)
    out["other_total_gib"] = round(sum(v[1] for _, v in rest) / _GIB, 3)
    out["other_alloc_gib"] = round(sum(v[2] for _, v in rest) / _GIB, 3)
    return out


def _site(frames) -> str:
    keys = []
    for f in frames or ():
        fn = str(f.get("filename", ""))
        if "sglang" not in fn and "deep_gemm" not in fn and "flashinfer" not in fn:
            continue
        i = fn.rfind("sglang/")
        short = fn[i + 7:] if i >= 0 else fn.rsplit("/", 2)[-1]
        keys.append("%s:%s:%s" % (short, f.get("line", "?"), f.get("name", "?")))
        if len(keys) == 3:
            break
    return " <- ".join(keys) if keys else "(no sglang frame)"


def _dump(tag: str, rank: int, fb_shape: tuple, peak_resv: int) -> None:
    t0 = time.time()
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception as e:  # noqa: BLE001
        _decline("memsnap snapshot failed: %s" % repr(e)[:120])
        return
    dev = torch.cuda.current_device()
    traces = snap.get("device_traces") or []
    tr = traces[dev] if dev < len(traces) else []
    last_t = _state["snap_last_time_us"]
    seg_alloc: Dict[str, List[int]] = {}
    seg_free = [0, 0]
    big_alloc: Dict[str, List[int]] = {}
    ooms = []
    max_t = last_t
    for ev in tr:
        t = int(ev.get("time_us", 0) or 0)
        if t and t <= last_t:
            continue
        max_t = max(max_t, t)
        act = ev.get("action")
        sz = int(ev.get("size", 0) or 0)
        if act == "segment_alloc":
            v = seg_alloc.setdefault(_site(ev.get("frames")), [0, 0, 0])
            v[0] += 1
            v[1] += sz
            v[2] = max(v[2], sz)
        elif act == "segment_free":
            seg_free[0] += 1
            seg_free[1] += sz
        elif act == "oom":
            ooms.append({"size": sz, "site": _site(ev.get("frames"))})
        elif act == "alloc" and sz >= (64 << 20):
            v = big_alloc.setdefault(_site(ev.get("frames")), [0, 0, 0])
            v[0] += 1
            v[1] += sz
            v[2] = max(v[2], sz)
    _state["snap_last_time_us"] = max_t
    live: Dict[str, List[int]] = {}
    for sg in snap.get("segments", ()):
        for b in sg.get("blocks", ()):
            if b.get("state") != "active_allocated" or int(b.get("size", 0)) < (64 << 20):
                continue
            v = live.setdefault(_site(b.get("frames")), [0, 0])
            v[0] += 1
            v[1] += int(b.get("size", 0))

    def top(d, n=12):
        rows = sorted(d.items(), key=lambda kv: -kv[1][1])[:n]
        return [{"site": k, "n": v[0], "gib": round(v[1] / _GIB, 3),
                 **({"max_mib": round(v[2] / (1 << 20), 1)} if len(v) > 2 else {})} for k, v in rows]

    rec = {
        "tag": tag, "rank": rank, "t": time.time(), "ntok": fb_shape[0], "bs": fb_shape[1],
        "maxseq": fb_shape[2], "maxpre": fb_shape[3],
        "alloc_gib": round(torch.cuda.memory_allocated() / _GIB, 3),
        "resv_gib": round(torch.cuda.memory_reserved() / _GIB, 3),
        "peak_resv_gib_fwd": round(peak_resv / _GIB, 3),
        "pools": _pool_summary(snap.get("segments", ())),
        "seg_alloc_since_last": top(seg_alloc), "seg_alloc_n": sum(v[0] for v in seg_alloc.values()),
        "seg_alloc_gib": round(sum(v[1] for v in seg_alloc.values()) / _GIB, 3),
        "seg_free_n": seg_free[0], "seg_free_gib": round(seg_free[1] / _GIB, 3),
        "big_alloc_since_last": top(big_alloc), "ooms": ooms[:8],
        "live_big": top(live), "n_trace_events": len(tr),
    }
    rec["dump_s"] = round(time.time() - t0, 2)
    try:
        os.makedirs(_SNAP_DIR, exist_ok=True)
        with open(os.path.join(_SNAP_DIR, "memsnap_r%d.jsonl" % max(rank, 0)), "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        _decline("memsnap write failed: %s" % repr(e)[:120])
        return
    _state["snap_dumps"] += 1
    logger.info("pfglue1 memsnap dump %s maxseq=%d resv=%.3f GiB seg_alloc=%d (%.3f GiB) in %.2f s",
                tag, fb_shape[2], rec["resv_gib"], rec["seg_alloc_n"], rec["seg_alloc_gib"], rec["dump_s"])


def begin(runner, forward_batch) -> Optional[dict]:
    """Called before the raw forward. Returns a context for end(), or None (not logged). Never raises."""
    if not _ON:
        return None
    try:
        return _begin(runner, forward_batch)
    except Exception as e:  # noqa: BLE001
        _decline("begin failed: %s" % repr(e)[:160])
        return None


def _begin(runner, forward_batch) -> Optional[dict]:
    if not torch.cuda.is_available():
        _decline("no cuda")
        return None
    if torch.cuda.is_current_stream_capturing():
        _decline("stream capturing")
        return None
    shape = _batch_shape(forward_batch)
    if shape[0] < _MIN_TOKENS and shape[2] < _MIN_SEQ:
        return None
    draft = bool(getattr(runner, "is_draft_worker", False))
    rank = _rank()
    key = ("draft" if draft else "target", rank)
    if key not in _engaged:
        _engaged.add(key)
        logger.info(
            "pfglue1 memlog engaged: rank %d runner %s min_tokens %d min_seq %d pools_every %d history %s",
            rank, key[0], _MIN_TOKENS, _MIN_SEQ, _POOLS_EVERY,
            ("rank0-from-seq-%d -> %s" % (_SNAP_START, _SNAP_DIR)) if _SNAP_DIR else "off",
        )
    record = bool(_SNAP_DIR) and rank == 0 and not draft
    if record and not _state["snap_on"] and not _state["snap_failed"] and shape[2] >= _SNAP_START:
        try:
            torch.cuda.memory._record_memory_history(
                enabled="all", context="alloc", stacks="python", max_entries=_SNAP_ENTRIES
            )
            _state["snap_on"] = True
            logger.info("pfglue1 memsnap engaged: rank 0 history on at maxseq %d (entries %d) -> %s",
                        shape[2], _SNAP_ENTRIES, _SNAP_DIR)
        except Exception as e:  # noqa: BLE001
            _state["snap_failed"] = True
            _decline("memsnap record_memory_history failed: %s" % repr(e)[:120])
    ctx = {
        "t": time.time(), "shape": shape, "draft": draft, "rank": rank, "record": record,
        "alloc0": torch.cuda.memory_allocated(), "resv0": torch.cuda.memory_reserved(), "st0": _stats(),
    }
    torch.cuda.reset_peak_memory_stats()
    return ctx


def end(ctx: Optional[dict]) -> None:
    """Called after the raw forward returned (host side; the GPU may still be running it)."""
    if ctx is None:
        return
    try:
        alloc1 = torch.cuda.memory_allocated()
        resv1 = torch.cuda.memory_reserved()
        apk = torch.cuda.max_memory_allocated()
        rpk = torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        st1 = _stats()
        st0 = ctx["st0"]
        ntok, bs, maxseq, maxpre = ctx["shape"]
        _state["n"] += 1
        logger.info(
            "pfglue1 memlog fwd r=%d %s n=%d ntok=%d bs=%d maxseq=%d maxpre=%d | alloc %.3f->%.3f peak %.3f | "
            "resv %.3f->%.3f peak %.3f | free %.3f nontorch %.3f total %.3f | retries +%d ooms +%d mallocs +%d "
            "frees +%d | host %.1f ms",
            ctx["rank"], "draft" if ctx["draft"] else "target", _state["n"], ntok, bs, maxseq, maxpre,
            ctx["alloc0"] / _GIB, alloc1 / _GIB, apk / _GIB, ctx["resv0"] / _GIB, resv1 / _GIB, rpk / _GIB,
            free / _GIB, (total - free - resv1) / _GIB, total / _GIB,
            st1["retries"] - st0["retries"], st1["ooms"] - st0["ooms"], st1["mallocs"] - st0["mallocs"],
            st1["frees"] - st0["frees"], (time.time() - ctx["t"]) * 1e3,
        )
        if ctx["record"] and _state["snap_on"]:
            due = None
            while _state["snap_next"] < len(_SNAP_AT) and maxseq >= _SNAP_AT[_state["snap_next"]]:
                due = "at%d" % _SNAP_AT[_state["snap_next"]]
                _state["snap_next"] += 1
            if _state["snap_dumps"] == 0:
                due = "start" if due is None else due
            elif due is None and rpk >= _state["snap_last_resv_peak"] + (1 << 30):
                due = "resv+1GiB"
            if due is not None and _state["snap_dumps"] < _SNAP_MAX:
                _state["snap_last_resv_peak"] = max(_state["snap_last_resv_peak"], rpk)
                _dump(due, ctx["rank"], ctx["shape"], rpk)
        elif _POOLS_EVERY > 0 and not (_SNAP_DIR and ctx["rank"] == 0):
            # The recording rank skips this: memory_snapshot() would convert the whole history every forward.
            last = _state["last_pool_resv"]
            if _state["n"] % _POOLS_EVERY == 0 or last is None or abs(resv1 - last) >= (256 << 20):
                _state["last_pool_resv"] = resv1
                ps = _pool_summary(torch.cuda.memory_snapshot())
                logger.info("pfglue1 memlog pools r=%d n=%d maxseq=%d %s", ctx["rank"], _state["n"], maxseq,
                            json.dumps(ps, separators=(",", ":")))
    except Exception as e:  # noqa: BLE001
        _decline("end failed: %s" % repr(e)[:160])
