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
     the ``dftd`` set_internal_state handler logs it on every switch.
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
            "n": torch.zeros(3, dtype=torch.int64, device=device),
            # [max |fast - stock|, max |stock|]
            "max": torch.zeros(2, dtype=torch.float32, device=device),
        }
    return st


def selftest_accumulate(fast, stock, key: str = "lm") -> None:
    import torch

    st = selftest_state(fast.device, key)
    a, b = fast.float(), stock.float()
    if a.shape != b.shape:  # never expected: count every element as a mismatch
        st["n"][0].add_(1)
        st["n"][1].add_(max(a.numel(), b.numel()))
        st["n"][2].add_(max(a.numel(), b.numel()))
        return
    bits = (a.view(torch.int32) != b.view(torch.int32)).sum()
    vals = ((a != b) & ~(torch.isnan(a) & torch.isnan(b))).sum()
    st["n"][0].add_(1)
    st["n"][1].add_(bits)
    st["n"][2].add_(vals)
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
    return {
        "calls": n[0], "bit_mismatch": n[1], "value_mismatch": n[2],
        "max_abs_diff": mx[0], "max_abs_ref": mx[1],
    }


def selftest_report(reset: bool = True):
    """The "lm" counters (keys calls, bit_mismatch, value_mismatch, max_abs_diff,
    max_abs_ref), plus the other keys' counters nested under their key."""
    if not _selftest:
        return None
    out = {}
    for key, st in _selftest.items():
        rep = _report_one(st, reset)
        if key == "lm":
            out.update(rep)
        else:
            out[key] = rep
    return out
