"""dftd: DEP MTP draft-path switches (one bitmask, default 0 = stock).

SGLANG_DFTD=<mask> at start; the ``dftd`` set_internal_state key changes it at
runtime and recaptures the draft and target decode graphs (same-server A/Bs).
Every switch is exact: bit-identical, or IEEE-equal values (-0.0 for +0.0) where
noted.

  1  GLUE: the TP draft-glue switches (SGLANG_OPT_LAZY_ZERO_ALLOCATOR,
     SGLANG_OPT_LEAN_DRAFT_DECODE_METADATA, SGLANG_OPT_FOLD_DRAFT_MROPE_ADD,
     SGLANG_OPT_DRAFT_DUAL_EH_NORM) under any parallel layout.
  2  LMHEAD: TP LM head all-to-all on the equal-padded (CUDA-graph) layout: hidden
     rows gathered with the NVLink push all-gather (no zero-fill + all-reduce, no
     per-call cumsum of the DP token counts), logits unstacked and cast to FP32 in
     one pass after the all-to-all.
  4  A2A: with LMHEAD, the logits all-to-all is a Lamport push over the group's
     NVLink workspace instead of NCCL, fused with the unstack + FP32 cast.
  8  SELFTEST (measurement only, with LMHEAD): run the stock LM-head path as well,
     serve its logits, and count (on device, inside CUDA graphs too) the calls, the
     elements whose bits differ, the elements whose values differ (-0.0 == +0.0),
     and the largest absolute difference. ``selftest_report`` reads and resets them;
     the ``dftd`` set_internal_state handler logs it on every switch. The LM-head
     counters are also split into this rank's live rows and its graph padding rows
     (the replaying graph's real / padded count, written by the graph runners before
     each replay; an idle DP rank's rows are all padding), each with the NaN count
     of either path.
 16  MMAG: with LMHEAD, gather the hidden rows with the multimem (NVLS) all-gather
     (triton_symm_mem_ag) even where the group has a push plane (world <= 16); above
     16 ranks (no push plane, e.g. DEP32) LMHEAD uses it whenever it was built.
 32  VERIFY: the LMHEAD path also for the target's verify LM head (not sharded
     verify).
 64  P32: the hidden gather and (with A2A) the logits all-to-all on the dftd plane
     (device_communicators/dftd_plane.py: own torch-symmetric Lamport push plane)
     even where the shared push plane exists; above 16 ranks the plane is the default
     whenever it was built (MMAG selects the multimem gather instead).
128  EHCOL: the NextN draft's eh_proj column-parallel under attention DP on the
     equal-padded layout: the [R, 2H] inputs are all-gathered on the dftd plane, each
     rank multiplies all W * R rows by its H / W output columns of the (unchanged,
     replicated) weight, and a Lamport all-to-all returns every rank its [R, H] rows
     (BF16). Each output element is the same K = 2H dot product (GEMM tiling may
     differ: accumulation order only, Q2).
256  GATHERV: as SGLANG_DP_USE_GATHERV=1 (is_dp_gatherv_active), switchable at
     runtime for same-server A/Bs of that env.
"""

from __future__ import annotations

import os

GLUE = 1
LMHEAD = 2
A2A = 4
SELFTEST = 8
MMAG = 16
VERIFY = 32
P32 = 64
EHCOL = 128
GATHERV = 256


def _parse(value) -> int:
    try:
        return int(str(value).strip() or "0", 0)
    except ValueError:
        return 0


_flags = _parse(os.environ.get("SGLANG_DFTD", "0"))


def get() -> int:
    return _flags


def set_flags(value: int) -> int:
    """Set the mask (also exported to the environment); returns the old one."""
    global _flags
    old = _flags
    _flags = int(value)
    os.environ["SGLANG_DFTD"] = str(_flags)
    return old


def on(bit: int) -> bool:
    return bool(_flags & bit)


# SELFTEST counters, allocated before graph capture (prebuild_dftd_gathers) so captured
# graphs accumulate into the same storage on every replay. One set per key: "lm" (LM
# head logits) and "eh" (EHCOL eh_proj output).
_selftest: dict = {}


def selftest_state(device, key: str = "lm"):
    st = _selftest.get(key)
    if st is None:
        import torch

        st = _selftest[key] = {
            # [calls, bit_mismatch, value_mismatch, then the live / padding split
            # (_SPLIT): calls with a known live count, and per part bit_mismatch,
            # value_mismatch, nan_fast, nan_stock, rows]
            "n": torch.zeros(3 + len(_SPLIT), dtype=torch.int64, device=device),
            # [max |fast - stock|, max |stock|]
            "max": torch.zeros(2, dtype=torch.float32, device=device),
        }
    return st


_SPLIT = (
    "split_calls",
    "live_bit_mismatch", "live_value_mismatch", "live_nan_fast", "live_nan_stock", "live_rows",
    "pad_bit_mismatch", "pad_value_mismatch", "pad_nan_fast", "pad_nan_stock", "pad_rows",
)

# SELFTEST live-row source for captured graphs, one per graph kind (the forward mode
# key the graph was captured with): [real, padded] count (requests or tokens, one
# unit per write) of the graph being replayed. Allocated with the counters (before
# capture); each graph runner writes its own before every replay while SELFTEST is
# on (selftest_note_replay); a captured LM head reads its mode's on device, so a
# rank's live rows are rows * real // padded (its real rows come first).
_selftest_live: dict = {}


# Per forward mode LM-head counters ("lm.<mode>", allocated with "lm" before capture).
SELFTEST_MODE_KEYS = (
    "lm.decode", "lm.target_verify", "lm.draft_extend_v2", "lm.idle", "lm.other",
)


def selftest_mode_key(forward_mode) -> str:
    name = "lm." + (getattr(forward_mode, "name", "") or "").lower()
    return name if name in SELFTEST_MODE_KEYS else "lm.other"


def selftest_live_buf(device=None, key: str = "lm.other"):
    buf = _selftest_live.get(key)
    if buf is None and device is not None:
        import torch

        buf = _selftest_live[key] = torch.ones(2, dtype=torch.int64, device=device)
    return buf


def selftest_note_replay(forward_batch, real: int, padded: int, capture_mode=None) -> None:
    """A graph runner, before a replay: its real and padded count (SELFTEST only).
    capture_mode: the forward mode the runner captured with (default: the batch's)."""
    if not (_flags & SELFTEST):
        return
    mode_key = selftest_mode_key(
        capture_mode if capture_mode is not None else forward_batch.forward_mode
    )
    buf = _selftest_live.get(mode_key)
    if buf is None:
        return
    mode = getattr(forward_batch, "_original_forward_mode", None)
    if (mode is not None and mode.is_idle()) or forward_batch.forward_mode.is_idle():
        real = 0
    buf[0].fill_(max(int(real), 0))
    buf[1].fill_(max(int(padded), 1))


def selftest_accumulate(fast, stock, key: str = "lm", live_rows=None) -> None:
    """live_rows: this rank's live row count (int, or a device scalar inside a
    captured graph); rows past it are graph padding. None: no split."""
    import torch

    st = selftest_state(fast.device, key)
    a, b = fast.float(), stock.float()
    if a.shape != b.shape:  # never expected: count every element as a mismatch
        st["n"][0].add_(1)
        st["n"][1].add_(max(a.numel(), b.numel()))
        st["n"][2].add_(max(a.numel(), b.numel()))
        return
    bits_e = a.view(torch.int32) != b.view(torch.int32)
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    vals_e = (a != b) & ~(nan_a & nan_b)
    bits = bits_e.sum()
    vals = vals_e.sum()
    st["n"][0].add_(1)
    st["n"][1].add_(bits)
    st["n"][2].add_(vals)
    if live_rows is not None and a.dim() >= 1:
        rows = a.shape[0]
        live = torch.arange(rows, device=a.device) < live_rows
        live_rows_n = live.sum()
        live = live.view(rows, *([1] * (a.dim() - 1)))

        def part(m):
            return [(bits_e & m).sum(), (vals_e & m).sum(), (nan_a & m).sum(), (nan_b & m).sum()]

        one = torch.ones((), dtype=torch.int64, device=a.device)
        split = torch.stack(
            [one]
            + part(live) + [live_rows_n]
            + part(~live) + [rows - live_rows_n]
        )
        st["n"][3:].add_(split)
    finite = torch.isfinite(a) & torch.isfinite(b)
    zero = torch.zeros_like(a)
    d = torch.where(finite, (a - b).abs(), zero).amax()
    r = torch.where(finite, b.abs(), zero).amax()
    torch.maximum(st["max"], torch.stack((d, r)), out=st["max"])


def _report_one(st, reset: bool):
    n = st["n"].tolist()
    mx = st["max"].tolist()
    if reset:
        st["n"].zero_()
        st["max"].zero_()
    out = {
        "calls": n[0], "bit_mismatch": n[1], "value_mismatch": n[2],
        "max_abs_diff": mx[0], "max_abs_ref": mx[1],
    }
    if len(n) > 3 and n[3]:
        sp = dict(zip(_SPLIT, n[3:]))
        out["split_calls"] = sp["split_calls"]
        for part in ("live", "pad"):
            out[part] = {
                k: sp[f"{part}_{k}"]
                for k in ("rows", "bit_mismatch", "value_mismatch", "nan_fast", "nan_stock")
            }
    return out


def selftest_report(reset: bool = True):
    """The "lm" counters (keys calls, bit_mismatch, value_mismatch, max_abs_diff,
    max_abs_ref; with the live / pad split: split_calls, live and pad, each rows,
    bit_mismatch, value_mismatch, nan_fast, nan_stock), plus the other keys'
    counters nested under their key (the per forward mode "lm.<mode>" ones only
    when they saw calls)."""
    if not _selftest:
        return None
    out = {}
    for key, st in _selftest.items():
        rep = _report_one(st, reset)
        if key == "lm":
            out.update(rep)
        elif rep["calls"] or not key.startswith("lm."):
            out[key] = rep
    return out
