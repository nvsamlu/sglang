"""Fused FP8 sparse MLA decode for GLM LoopLM: the CUDA implementation of the
``glm_loop_sparse_decode.sparse_mla_decode`` contract for an fp8 e4m3 KV cache.

Coverage: SM100 / SM103 / SM107 with a JIT toolchain of CUDA 13.0 or newer (CUDA 13.2+
converts the KV bytes with cvt.rn.bf16x2.e4m3x2, older toolchains through f16x2); KV fp8 e4m3 at unit scale, 576 bytes per key (V = the
first 512 dims); a 512 + 64 dim bf16 query; local heads a multiple of 8; Top-K counts of
each bank a multiple of 16 (the largest cluster splits it evenly). One launch, no
workspace.
The Triton split-K + reduce serves every other case (bf16 KV, other GPUs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import jit_cuda_version

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_D_LATENT = 512


# TODO(yz-wqf): add fused kernels for a bf16 KV cache, which runs the Triton split-K today.
def fp8_sparse_decode_supported(*, kv_dtype: torch.dtype, num_heads: int) -> bool:
    return (
        kv_dtype == torch.float8_e4m3fn
        and (num_heads % 8 == 0 or (num_heads == 4 and _h4_coverage()))
        and _toolchain_supported()
    )


def _h4_coverage() -> bool:
    # TP16 (4 heads per rank): one 8-head group whose heads 4..7 are padding.
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_GLM_LOOP_H4_COVERAGE.get())


@cache_once
def _toolchain_supported() -> bool:
    # CUDA 13.2+ (PTX ISA 9.2) has cvt.rn.bf16x2.e4m3x2; older toolchains widen through f16x2.
    arch = current_arch()
    return (
        arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(10, 7)
    ) and jit_cuda_version() >= (13, 0)


# Campaign l3cmb-1 PADpush (opt-in: SGLANG_L3CMB1_PADPUSH; set_internal_state key l3cmb1_padpush recaptures): with
# fewer local heads than the 8-head group (TP16: 4 + 4 padding), the cluster merge pushes and broadcasts only the
# real heads' partials (kSkipPadHeads; half the DSMEM merge bytes at TP16). Bitwise: the padding heads are never
# stored. Read at every call, so a graph recapture flips captured launches; padpush_calls counts the calls that took
# it (engagement, reset by the key).
padpush_calls = 0


def _skip_pad(num_heads: int, heads_per_group: int) -> bool:
    global padpush_calls
    if heads_per_group != 8 or num_heads >= heads_per_group:
        return False
    from sglang.srt.environ import envs

    if not envs.SGLANG_L3CMB1_PADPUSH.get():
        return False
    padpush_calls += 1
    return True


# Campaign l3cmb-1 QW (opt-in: SGLANG_L3CMB1_QSPREAD; set_internal_state key l3cmb1_attn bit 1 recaptures): the 8-head
# kernel's 16 query bulk copies come from warps 1..8 instead of warp 0's lanes, whose lane-serialized issue (~1 us)
# delayed warp 0's KV rows (kQSpread). Bitwise. Read at every call (as PADpush); qspread_calls counts engagements.
qspread_calls = 0


def _q_spread(heads_per_group: int) -> bool:
    global qspread_calls
    if heads_per_group != 8:
        return False
    from sglang.srt.environ import envs

    if not envs.SGLANG_L3CMB1_QSPREAD.get():
        return False
    qspread_calls += 1
    return True


# Campaign l3cmb-1 gather4 (opt-in: SGLANG_L3CMB1_G4; set_internal_state key l3cmb1_attn bit 2 recaptures): the
# 8-head kernel loads KV rows by TMA gather4, four rows per instruction from lanes 0..3 of each warp, instead of one
# lane-serialized bulk copy per row (kG4; per-bank tensor maps built and cached by the launcher). Bitwise. Read at
# every call (as PADpush); g4_calls counts engagements.
g4_calls = 0


def _g4(heads_per_group: int) -> bool:
    global g4_calls
    if heads_per_group != 8:
        return False
    from sglang.srt.environ import envs

    if not envs.SGLANG_L3CMB1_G4.get():
        return False
    g4_calls += 1
    return True


def _cpp_args(heads_per_group: int, cluster: int, mode: int, skip_pad: bool, q_spread: bool, g4: bool = False):
    """Template arguments; the stock instance keeps its own (and its JIT cache key)."""
    if g4:
        return make_cpp_args(heads_per_group, cluster, mode, skip_pad, q_spread, True)
    if q_spread:
        return make_cpp_args(heads_per_group, cluster, mode, skip_pad, True)
    if skip_pad:
        return make_cpp_args(heads_per_group, cluster, mode, True)
    return make_cpp_args(heads_per_group, cluster) if mode == 0 else make_cpp_args(heads_per_group, cluster, mode)


@cache_once
def _jit_fp8_sparse_decode_module(
    heads_per_group: int, cluster: int, skip_pad: bool = False, q_spread: bool = False, g4: bool = False
) -> Module:
    if not _toolchain_supported():
        raise RuntimeError(
            "glm_loop_fp8_sparse_decode needs SM100 / SM103 / SM107 and a CUDA 13.0+ JIT toolchain"
        )
    if heads_per_group not in (8, 16) or cluster not in (4, 8, 16):
        raise RuntimeError(
            f"heads per group must be 8 or 16 and cluster size 4, 8 or 16, got "
            f"{heads_per_group} and {cluster}"
        )
    # The stock module keeps its template arguments (and JIT cache key); PADpush / QSpread are a 4th / 5th one.
    args = _cpp_args(heads_per_group, cluster, 0, skip_pad, q_spread, g4)
    return load_jit(
        "glm_loop_fp8_sparse_decode",
        *args,
        cuda_files=["attention/glm_loop_fp8_sparse_decode.cuh"],
        cuda_wrappers=[("run", f"GlmLoopFp8SparseDecode<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _jit_fp8_sparse_decode_lamport_module(
    cluster: int, mode: int = 1, cuda_file: str = "", skip_pad: bool = False, q_spread: bool = False, g4: bool = False
) -> Module:
    """The 8-head kernel whose output goes to a Lamport double buffer (campaign a1-lite); mode 2 adds the per-CTA
    store delay of the deadlock fuzz. ``cuda_file`` (absolute path) overrides the in-tree source (benches)."""
    if not _toolchain_supported():
        raise RuntimeError(
            "glm_loop_fp8_sparse_decode needs SM100 / SM103 / SM107 and a CUDA 13.0+ JIT toolchain"
        )
    if cluster not in (4, 8, 16) or mode not in (1, 2):
        raise RuntimeError(f"Lamport output: cluster 4, 8 or 16 and mode 1 or 2, got {cluster}, {mode}")
    args = _cpp_args(8, cluster, mode, skip_pad, q_spread, g4)
    return load_jit(
        "glm_loop_fp8_sparse_decode_lamport",
        *args,
        cuda_files=[cuda_file or "attention/glm_loop_fp8_sparse_decode.cuh"],
        cuda_wrappers=[("run_lamport", f"GlmLoopFp8SparseDecode<{args}>::run_lamport")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _clusters_per_wave(cluster: int) -> int:
    from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

    # One CTA per SM: either kernel's shared memory exceeds half an SM.
    return get_max_active_clusters(cluster_size=cluster, occupancy=1)


# Relative GPU time of one full wave per (heads per group, cluster size): fewer CTAs per
# cluster read more key tiles each but fit more clusters in a wave. Measured on B300 over
# a 106-call decode forward at 128k context; re-measure when the kernel changes.
_WAVE_COST = {
    (8, 16): 1.0,
    (16, 16): 1.25,
    (8, 8): 1.5,
    (16, 8): 1.8,
    (8, 4): 2.55,
    (16, 4): 3.05,
}


def _launch_config(*, rows: int, num_heads: int) -> tuple[int, int]:
    """The (heads per group, cluster size) with the least waves x wave cost."""

    def cost(config):
        heads_per_group, cluster = config
        clusters = rows * -(-num_heads // heads_per_group)
        waves = -(-clusters // _clusters_per_wave(cluster))
        return waves * _WAVE_COST[config]

    return min(
        (
            c
            for c in _WAVE_COST
            if num_heads % c[0] == 0 or (num_heads == 4 and c[0] == 8)
        ),
        key=cost,
    )


def _kv_rows(kv: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    # [slots, 1, 576] -> [slots, 576] as a view; the kernel takes the slot stride, so a
    # strided pool is read in place.
    if kv is None or kv.dim() == 2:
        return kv
    return kv.select(1, 0)


def sparse_mla_decode_fp8(
    *,
    q: torch.Tensor,
    q_rope: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    valid_rows: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, num_heads, 512]`` bf16: one softmax over bank A (and bank B).

    ``q`` is ``[rows, >= num_heads, >= 512]`` bf16 and ``q_rope`` ``[rows, >= num_heads, 64]``
    bf16, the first ``num_heads`` heads read in place; ``kv_*`` ``[slots, (1,) 576]`` fp8
    e4m3; ``idx_*`` ``[rows, topk_*]`` int32 slots, -1 masked; ``valid_rows`` an optional
    ``[rows]`` bool, rows that are False write zeros.
    """
    rows = q.shape[0]
    if out is None:
        out = torch.empty(
            (rows, num_heads, _D_LATENT), dtype=torch.bfloat16, device=q.device
        )
    heads_per_group, cluster = _launch_config(rows=rows, num_heads=num_heads)
    module = _jit_fp8_sparse_decode_module(
        heads_per_group,
        cluster,
        _skip_pad(num_heads, heads_per_group),
        _q_spread(heads_per_group),
        _g4(heads_per_group),
    )
    module.run(
        q[:, :num_heads, :_D_LATENT],
        q_rope[:, :num_heads],
        _kv_rows(kv_a),
        idx_a,
        _kv_rows(kv_b),
        idx_b,
        None if valid_rows is None else valid_rows.view(torch.uint8),
        out,
        sm_scale,
    )
    return out


LAMPORT_ROWS = 16


def lamport_buffer(num_heads: int, device) -> torch.Tensor:
    """[2, 16, num_heads, 512] bf16 filled with 0xFF (every word empty), for sparse_mla_decode_fp8_lamport."""
    return torch.full(
        (2, LAMPORT_ROWS, num_heads, _D_LATENT), -1, dtype=torch.int16, device=device
    ).view(torch.bfloat16)


def sparse_mla_decode_fp8_lamport(
    *,
    q: torch.Tensor,
    q_rope: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    att: torch.Tensor,
    phase_ctr: torch.Tensor,
    valid_rows: Optional[torch.Tensor] = None,
    skew_ns: Optional[torch.Tensor] = None,
    cuda_file: str = "",
) -> None:
    """sparse_mla_decode_fp8 with its output written as Lamport words into half (phase_ctr high word & 1) of ``att``
    ([2, 16, num_heads, 512] bf16, lamport_buffer); same values as the stock output. The consumer (BackTc lite)
    re-arms the other half and flips the phase after reading every row. num_heads 8 or 4 (TP16), rows <= 16.
    ``skew_ns`` ([rows * groups * cluster] int32 ns) selects the fuzz build (a delay per CTA before its stores)."""
    rows = q.shape[0]
    if num_heads not in (4, 8) or rows > LAMPORT_ROWS:
        raise ValueError(f"Lamport output: 4 or 8 heads and <= 16 rows, got {num_heads}, {rows}")
    hpg, cluster = _launch_config(rows=rows, num_heads=num_heads)
    if hpg != 8:
        raise ValueError(f"Lamport output needs the 8-head kernel, launch config {(hpg, cluster)}")
    module = _jit_fp8_sparse_decode_lamport_module(
        cluster, 1 if skew_ns is None else 2, cuda_file, _skip_pad(num_heads, hpg), _q_spread(hpg), _g4(hpg)
    )
    module.run_lamport(
        q[:, :num_heads, :_D_LATENT],
        q_rope[:, :num_heads],
        _kv_rows(kv_a),
        idx_a,
        _kv_rows(kv_b),
        idx_b,
        None if valid_rows is None else valid_rows.view(torch.uint8),
        att,
        phase_ctr,
        skew_ns,
        sm_scale,
    )


# tpmk-2 a1-lite binding: a consumer that will read the attention output from a Lamport buffer (BackTcLite) arms the
# NEXT fused fp8 decode of exactly (rows, num_heads) before the attention runs; sparse_mla_decode's fused branch takes
# the arm and runs sparse_mla_decode_fp8_lamport instead (no plain output). Anything else leaves the arm untaken, and
# the consumer, seeing it untaken, reads the plain output as stock. One arm at a time (forward is sequential).
_lamport_armed: Optional[tuple] = None
_lamport_taken = False


def lamport_arm(rows: int, num_heads: int, att: torch.Tensor, phase_ctr: torch.Tensor) -> None:
    global _lamport_armed, _lamport_taken
    _lamport_armed = (int(rows), int(num_heads), att, phase_ctr)
    _lamport_taken = False


def lamport_take(rows: int, num_heads: int) -> Optional[tuple]:
    """(att, phase_ctr) when the next decode of (rows, num_heads) is armed (the arm is consumed), else None."""
    global _lamport_armed, _lamport_taken
    a = _lamport_armed
    if a is None or a[0] != int(rows) or a[1] != int(num_heads):
        return None
    _lamport_armed = None
    _lamport_taken = True
    return a[2], a[3]


def lamport_disarm() -> bool:
    """Clear any arm; True when the armed decode ran the Lamport entry since the arm."""
    global _lamport_armed, _lamport_taken
    taken = _lamport_taken
    _lamport_armed = None
    _lamport_taken = False
    return taken
