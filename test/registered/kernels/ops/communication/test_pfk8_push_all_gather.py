"""pfk-8 zero-copy push CP AllGather (SGLANG_PFK8_AG_SLOT_MB) against NCCL all_gather_into_tensor, bitwise.

Built through sglang's own cp_mnnvl_comm (the dispatch the engine uses) with the push slab, as pfk-8's bench/mb_push.py:
  exact     : rank-major gathers of the served CP4 hidden-gather shapes (4096 / 2560 / 2048 / 1040 rows x 6144 B per
              rank: every 16k-token chunk of a long prompt, positions 131072..1048575 included, gathers these shapes;
              the gather moves bytes and does not read positions) and odd sizes, vs the expectation and vs NCCL, plus
              a sha256 of the whole gathered buffer per arm (printed).
  view      : the engine's 2-D uint8 [rows, 6144] call viewed as fp8 aliases the slab.
  gates     : the default minimum declines <= 24 MiB and takes above; the switch off declines.
  fuzz      : eager calls with sizes / blocks / unroll from a shared RNG, per-rank skew before the call and a per-rank
              slow consumer after it (a broken entry handshake lets a fast peer overwrite the slab), interleaved NCCL.
  graph     : a captured graph of push calls whose shards change on every replay (device counter), with skew.
Run with ``python <this file>``; it relaunches under torchrun on 4 GPUs.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import random
import types

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="4-gpu-b200")

HB = 6144  # fp8 hidden row bytes (GLM-5.4 hidden 6144, MXFP8)


@cache_once
def _init():
    os.environ.setdefault("SGLANG_PFK4_CP_AG_ONESHOT", "1")
    os.environ["SGLANG_PFK8_AG_SLOT_MB"] = "96"
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=dev)
    atexit.register(dist.destroy_process_group)
    gloo = dist.new_group(backend="gloo")
    torch.zeros(1, device=dev)

    from sglang.srt.distributed.device_communicators import symm_workspace as SW
    from sglang.srt.layers.cp import cp_mnnvl_comm as C

    SW._SUPPORTED[gloo.group_name] = True
    C.set_push_ag_enabled(True)
    co = types.SimpleNamespace(world_size=world, rank_in_group=rank, cpu_group=gloo)
    assert C.ensure_cp_mnnvl_comm_ready(co), "cp comm not supported"
    st = getattr(co, C._OWNER_ATTR)
    assert st.push_ptr_table is not None, "push path not built"
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234)  # the same base pattern on every rank
    base = torch.randint(0, 256, (4096 * HB,), generator=gen, device=dev, dtype=torch.uint8)
    return types.SimpleNamespace(C=C, co=co, st=st, rank=rank, W=world, dev=dev, base=base,
                                 default_min=st.push_min_bytes)


def _shard(E, q, it, nbytes, out=None):
    if isinstance(it, torch.Tensor):
        c = ((it * 389 + q * 977 + 11) % 256).to(torch.uint8)
    else:
        c = (q * 977 + it * 389 + 11) % 256
    if out is None:
        return E.base[:nbytes] + c
    torch.add(E.base[:nbytes], c, out=out)
    return out


def _bad(E, out, it, nbytes):
    d = out.reshape(-1).view(E.W, nbytes) - E.base[:nbytes]
    qs = torch.arange(E.W, device=E.dev, dtype=torch.int64)
    c = ((it * 389 + qs * 977 + 11) % 256).to(torch.uint8)
    return (d != c.view(E.W, 1)).any().to(torch.int64)


def _push(E, src):
    out = E.C.try_cp_push_all_gather_rank_major(E.co, src)
    assert out is not None, f"push declined {tuple(src.shape)}"
    return out


def _nccl(E, src):
    o = torch.empty(src.numel() * E.W, dtype=torch.uint8, device=E.dev)
    dist.all_gather_into_tensor(o, src.reshape(-1))
    return o


def _sum_all(x: int) -> int:
    t = torch.tensor([int(x)], device=torch.cuda.current_device())
    dist.all_reduce(t)
    return int(t.item())


def _sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def test_exact_served_shapes_and_hash():
    E = _init()
    E.C.set_push_ag_enabled(True)
    E.st.push_min_bytes = 0
    bad = []
    sizes = [4096 * HB, 2560 * HB, 2048 * HB, 1040 * HB, 1024 * HB, 16 * HB, 16, 4096, 12345 * 16, 7 * HB + 16]
    for i, nbytes in enumerate(sizes):
        it = 100 + i
        src = _shard(E, E.rank, it, nbytes)
        a = _push(E, src).reshape(-1).clone()
        b = _nccl(E, src)
        torch.cuda.synchronize()
        ha, hb = _sha(a), _sha(b)
        if E.rank == 0:
            print(f"pfk8 exact {nbytes} B/rank: push {ha} nccl {hb}")
        if int(_bad(E, a, it, nbytes).item()) or int(_bad(E, b, it, nbytes).item()) or ha != hb:
            bad.append(nbytes)
    E.st.push_min_bytes = E.default_min
    assert _sum_all(len(bad)) == 0, f"rank {E.rank} bad sizes {bad}"


def test_view_fp8_aliases_slab():
    E = _init()
    E.C.set_push_ag_enabled(True)
    it = 200
    src = _shard(E, E.rank, it, 4096 * HB).view(4096, HB)
    o = _push(E, src)
    ok = tuple(o.shape) == (4096 * E.W, HB) and int(_bad(E, o, it, 4096 * HB).item()) == 0
    ok = ok and o.view(torch.float8_e4m3fn).data_ptr() == E.st.push_slab.data_ptr()
    assert _sum_all(0 if ok else 1) == 0


def test_default_min_and_switch():
    E = _init()
    E.C.set_push_ag_enabled(True)
    E.st.push_min_bytes = E.default_min
    declined_small = E.C.try_cp_push_all_gather_rank_major(E.co, _shard(E, E.rank, 300, 1024 * HB)) is None
    taken_big = E.C.try_cp_push_all_gather_rank_major(E.co, _shard(E, E.rank, 301, 1025 * HB)) is not None
    E.C.set_push_ag_enabled(False)
    off_declines = E.C.try_cp_push_all_gather_rank_major(E.co, _shard(E, E.rank, 302, 4096 * HB)) is None
    E.C.set_push_ag_enabled(True)
    torch.cuda.synchronize()
    assert _sum_all(0 if (declined_small and taken_big and off_declines) else 1) == 0, (
        declined_small, taken_big, off_declines)


def test_fuzz_eager():
    E = _init()
    E.st.push_min_bytes = 0
    rng = random.Random(4242)  # same call sequence on every rank
    skew = random.Random(1000 + E.rank)
    mism = torch.zeros((), dtype=torch.int64, device=E.dev)
    n_push = 0
    for i in range(600):
        it = 1000 + i
        cyc = skew.choice((0, 0, 0, 2000, 20000, 200000))
        if cyc:
            torch.cuda._sleep(cyc)
        if rng.random() < 0.85:
            E.C.set_push_ag_enabled(True, blocks=rng.choice((1, 7, 38, 64, 128)), unroll=rng.choice((1, 2, 4, 8)))
            nbytes = 16 * rng.choice((1, 3, 64, 1025, 4096, 36864, 384 * 1040, 384 * 2048, 384 * 4096))
            out = _push(E, _shard(E, E.rank, it, nbytes))
            dly = skew.choice((0, 0, 0, 5000, 50000, 500000))
            if dly:
                torch.cuda._sleep(dly)
            mism += _bad(E, out, it, nbytes)
            n_push += 1
        else:
            nbytes = 16 * rng.choice((64, 384 * 1024))
            mism += _bad(E, _nccl(E, _shard(E, E.rank, it, nbytes)), it, nbytes)
    torch.cuda.synchronize()
    E.C.set_push_ag_enabled(True)
    E.st.push_min_bytes = E.default_min
    total = _sum_all(int(mism.item()))
    if E.rank == 0:
        print(f"pfk8 eager fuzz: {n_push} push calls per rank, mismatches (all ranks) {total}")
    assert total == 0


def test_graph_replay_changing_shards():
    E = _init()
    E.st.push_min_bytes = 0
    skew = random.Random(2000 + E.rank)
    ctr = torch.zeros((), dtype=torch.int64, device=E.dev)
    mism = torch.zeros((), dtype=torch.int64, device=E.dev)
    geo = [4096 * HB, 16 * HB, 2560 * HB, 16, 1040 * HB]
    cfg = [(64, 4), (128, 8), (38, 2), (7, 1), (96, 4)]
    bufs = [torch.empty(g, dtype=torch.uint8, device=E.dev) for g in geo]

    def body():
        ctr.add_(1)
        for j, (g, b) in enumerate(zip(geo, bufs)):
            itj = ctr * 16 + j
            _shard(E, E.rank, itj, g, out=b)
            E.C.set_push_ag_enabled(True, blocks=cfg[j][0], unroll=cfg[j][1])
            mism.add_(_bad(E, _push(E, b), itj, g))

    s = torch.cuda.Stream(device=E.dev)
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    torch.cuda.synchronize()
    mism.zero_()
    for r in range(200):
        if r % 5 == 0:
            torch.cuda._sleep(skew.choice((0, 5000, 50000, 500000)))
        g.replay()
    torch.cuda.synchronize()
    del g
    E.C.set_push_ag_enabled(True)
    E.st.push_min_bytes = E.default_min
    total = _sum_all(int(mism.item()))
    if E.rank == 0:
        print(f"pfk8 graph: {200 * len(geo)} push calls per rank, mismatches (all ranks) {total}")
    assert total == 0


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
