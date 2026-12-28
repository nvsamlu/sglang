"""Bit-exactness of the opt-in draft-path glue removals (draft-1's draft-glue-3, all default off).

1. SGLANG_OPT_LEAN_DRAFT_DECODE_METADATA: fused_dsa_decode_metadata(seq_len_offset=k) equals
   fused_dsa_decode_metadata(seq_lens + k) on every output.
2. SGLANG_OPT_FOLD_DRAFT_MROPE_ADD: draft_topk1_postprocess(mrope_positions=m) equals the
   separate m.add_(1), eager and under CUDA graph replay.
3. SGLANG_OPT_DRAFT_DUAL_EH_NORM: fused_dual_rmsnorm into the eh_input halves equals
   cat(rmsnorm(e), rmsnorm(h)) bit for bit (GLM-5.4 hidden 6144).
4. SGLANG_OPT_LAZY_ZERO_ALLOCATOR: BumpAllocator holds no buffer before allocate() and
   hands out zeros.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

DEV = torch.device("cuda")


@pytest.mark.parametrize(
    "bs,max_len,page,with_pt1,topk",
    [
        (1, 70016, 64, False, 2048),
        (3, 70016, 64, True, 2048),
        (4, 131072, 64, False, 2048),
        (2, 4096, 64, True, 512),
    ],
)
def test_decode_metadata_offset(bs, max_len, page, with_pt1, topk):
    from sglang.kernels.ops.attention.dsa.metadata import fused_dsa_decode_metadata

    g = torch.Generator(device="cpu").manual_seed(bs * 7 + topk)
    rows = 8
    req_to_token = torch.randint(
        0, 1 << 22, (rows, max_len + 64), generator=g, dtype=torch.int32
    ).to(DEV)
    rpi = torch.randperm(rows, generator=g)[:bs].to(torch.int64).to(DEV)
    for off in (1, 2, 3, 4):
        seq = torch.randint(1, max_len - off, (bs,), generator=g, dtype=torch.int64).to(
            DEV
        )
        outs = []
        for mode in ("add", "fold"):

            def full(*shape):
                return torch.full(shape, -7, dtype=torch.int32, device=DEV)

            cache, cu = full(bs), full(bs + 1)
            pt1 = full(bs, max_len) if with_pt1 else None
            dsa, dcu = full(bs), full(bs + 1)
            real = full(bs, max_len // page + 1)
            kw = dict(
                req_pool_indices=rpi,
                req_to_token=req_to_token,
                cache_seqlens=cache,
                cu_seqlens_k=cu,
                page_table_1=pt1,
                dsa_cache_seqlens=dsa,
                dsa_cu_seqlens_k=dcu,
                real_page_table=real,
                bs=bs,
                max_len=max_len,
                dsa_index_topk=topk,
                physical_page_size=page,
            )
            if mode == "add":
                fused_dsa_decode_metadata(seq_lens=seq + off, **kw)
            else:
                fused_dsa_decode_metadata(seq_lens=seq, seq_len_offset=off, **kw)
            outs.append([cache, cu, dsa, dcu, real] + ([pt1] if with_pt1 else []))
        torch.cuda.synchronize()
        for a, b in zip(*outs):
            assert torch.equal(a, b), f"offset {off}"


def _topk1_state(bs):
    pos = torch.arange(100, 100 + bs, dtype=torch.int64, device=DEV)
    mstore = torch.arange(0, 3 * 16, dtype=torch.int64, device=DEV).view(3, 16)
    dt = torch.full((bs, 5), -1, dtype=torch.int64, device=DEV)
    return pos, mstore, dt


@pytest.mark.parametrize("bs", [1, 3, 4])
def test_topk1_mrope_fold(bs):
    from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess

    vocab = 151552
    logits = torch.randn(
        (bs, vocab),
        generator=torch.Generator(device="cpu").manual_seed(bs),
        dtype=torch.float32,
    ).to(DEV)
    logits[0, 1234] = 50.0

    res = []
    for mode in ("sep", "fold"):
        pos, mstore, dt = _topk1_state(bs)
        mrope = mstore[:, :bs]
        if mode == "sep":
            p, i = draft_topk1_postprocess(logits, pos, dt, 2)
            mrope.add_(1)
        else:
            p, i = draft_topk1_postprocess(logits, pos, dt, 2, mrope_positions=mrope)
        torch.cuda.synchronize()
        res.append((p.clone(), i.clone(), pos.clone(), mstore.clone(), dt.clone()))
    for a, b in zip(*res):
        assert torch.equal(a, b), "eager"

    res = []
    for mode in ("sep", "fold"):
        pos, mstore, dt = _topk1_state(bs)
        mrope = mstore[:, :bs]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # JIT outside capture
            draft_topk1_postprocess(
                logits,
                pos.clone(),
                dt.clone(),
                1,
                mrope_positions=mstore.clone()[:, :bs] if mode == "fold" else None,
            )
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for k in range(4):
                if mode == "sep":
                    p, i = draft_topk1_postprocess(logits, pos, dt, k + 1)
                    mrope.add_(1)
                else:
                    p, i = draft_topk1_postprocess(
                        logits, pos, dt, k + 1, mrope_positions=mrope
                    )
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        res.append((p.clone(), i.clone(), pos.clone(), mstore.clone(), dt.clone()))
    for a, b in zip(*res):
        assert torch.equal(a, b), "graph"


@pytest.mark.parametrize("n", [1, 4, 6, 24, 600, 8192])
def test_dual_eh_norm_bitwise(n):
    from sglang.kernels.ops.layernorm.norm import (
        can_use_dual_rmsnorm,
        fused_dual_rmsnorm,
        rmsnorm,
    )

    hidden, eps = 6144, 1e-5
    gw = torch.Generator(device="cpu").manual_seed(7)
    ew = (1 + 0.1 * torch.randn(hidden, generator=gw)).to(torch.bfloat16).to(DEV)
    hw = (1 + 0.1 * torch.randn(hidden, generator=gw)).to(torch.bfloat16).to(DEV)
    g = torch.Generator(device="cpu").manual_seed(n)
    x = (0.02 * torch.randn((n, hidden), generator=g)).to(torch.bfloat16).to(DEV)
    h = (3.0 * torch.randn((n, hidden), generator=g)).to(torch.bfloat16).to(DEV)
    h[:, :7] *= 40  # a few outlier channels
    assert can_use_dual_rmsnorm(x, h, ew, hw)
    e_out, h_out = torch.empty_like(x), torch.empty_like(h)
    rmsnorm(x, ew, e_out, eps)
    rmsnorm(h, hw, h_out, eps)
    ref = torch.cat((e_out, h_out), dim=-1)
    out = torch.full((n, 2 * hidden), float("nan"), dtype=torch.bfloat16, device=DEV)
    fused_dual_rmsnorm(x, ew, out[:, :hidden], eps, h, hw, out[:, hidden:], eps)
    torch.cuda.synchronize()
    assert (out.view(torch.int16) != ref.view(torch.int16)).sum().item() == 0


def test_lazy_bump_allocator(monkeypatch):
    import sglang.srt.utils.common as common

    monkeypatch.setattr(common, "_LAZY_ZERO_ALLOCATOR", True)
    a = common.BumpAllocator(2, torch.float32, DEV)
    assert a._buffer is None
    v = a.allocate(1)
    w = a.allocate(1)
    assert bool((v == 0).all()) and bool((w == 0).all())
    assert a._buffer.numel() == 2
