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
"""

from __future__ import annotations

import os

GLUE = 1
LMHEAD = 2
A2A = 4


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
