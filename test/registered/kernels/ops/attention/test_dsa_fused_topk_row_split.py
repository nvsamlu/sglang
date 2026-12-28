"""sglang#62104's attention-TP row split on the fused exact FP8 prefill top-k:
`Indexer._prefill_exact_fused_topk` on row ranges [lo, hi) with `row_lo` must give
every row the top-k of the unsplit call, through both the RAGGED out_offsets and
the PAGED page-table transform (whose token_to_batch_idx is sliced by row_lo).

Rows whose key sets differ are accepted only when every swapped key's logit lies
within the scores' split error (1e-5 of the row's max |logit|) of the k-th, as in
test_dsa_prefill_fp8_indexer.check_topk; the per-row order match is reported."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
    is_fp8_indexer_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

HEAD_DIM = 128
TOPK = 2048
PAGE = 64
# (ctx, extend rows): the last `rows` positions of each request, as a chunked
# prefill's extend; the first request is shorter than TOPK (-1 padding).
REQS = [(1500, 96), (40000, 300), (24000, 211), (70000, 420)]
OFF_STRIDE = 5  # out_offsets = ks + 5 * row: a row shift changes every value


def _ragged(reqs):
    ks, ke, rb = [], [], []
    cum = 0
    for b, (ctx, rows) in enumerate(reqs):
        for p in range(ctx - rows, ctx):
            ks.append(cum)
            ke.append(cum + p + 1)
            rb.append(b)
        cum += ctx
    t = lambda x: torch.tensor(x, dtype=torch.int32, device="cuda")
    return t(ks), t(ke), t(rb), cum


def _inputs(rows, keys, heads, seed):
    from deep_gemm.utils import per_custom_dims_cast_to_fp8

    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=g)
    kv = torch.randn(keys, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.rand(rows, heads, device="cuda", dtype=torch.float32, generator=g) + 0.1
    kv_fp8, kv_sf = per_custom_dims_cast_to_fp8(kv, (0,), False)
    return q.to(torch.float8_e4m3fn), w, kv_fp8.contiguous(), kv_sf.contiguous()


def _page_table(reqs, seed):
    pages = [-(-ctx // PAGE) for ctx, _ in reqs]
    g = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(sum(pages) + 17, device="cuda", generator=g).to(torch.int32)
    pt = torch.full((len(reqs), max(pages)), -1, dtype=torch.int32, device="cuda")
    at = 0
    for b, n in enumerate(pages):
        pt[b, :n] = perm[at : at + n]
        at += n
    return pt


def _metadata(offsets, paged, pt, rb):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    return SimpleNamespace(
        attn_metadata=SimpleNamespace(topk_indices_offset=offsets, page_size=PAGE),
        topk_transform_method=(
            TopkTransformMethod.PAGED if paged else TopkTransformMethod.RAGGED
        ),
        get_page_table_64=lambda: pt,
        get_token_to_batch_idx=lambda: rb,
    )


def _run(stub, q, w, kv, sf, ks, ke, md, bounds):
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    out = torch.full((q.shape[0], TOPK), -7, dtype=torch.int32, device="cuda")
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        Indexer._prefill_exact_fused_topk(
            stub, q[lo:hi], w[lo:hi], kv, sf, ks[lo:hi], ke[lo:hi], md,
            out[lo:hi], row_lo=lo,
        )
    torch.cuda.synchronize()
    return out


def _ref_paged(unpaged, pt, rb):
    p = unpaged.long()
    phys = pt.long()[rb.long()[:, None], (p.clamp(min=0) // PAGE)] * PAGE + p.clamp(min=0) % PAGE
    return torch.where(p >= 0, phys, torch.full_like(phys, -1)).to(torch.int32)


def _swaps_within_tol(full, split, q, w, kv, sf, ks, ke, rows):
    """For `rows` whose sets differ: every key in the symmetric difference has a
    logit within tol of the row's k-th (values are j + OFF_STRIDE * r)."""
    import deep_gemm

    r = torch.tensor(rows, device="cuda", dtype=torch.long)
    logits = deep_gemm.fp8_mqa_logits(
        q[r], (kv, sf), w[r], ks[r], ke[r], clean_logits=True
    )
    n = (ke[r] - ks[r]).long().clamp(max=TOPK)
    kth = logits.topk(TOPK, dim=1).values.gather(1, (n - 1).clamp(min=0)[:, None])
    tol = 1e-5 * logits.masked_fill(~torch.isfinite(logits), 0).abs().amax(1, keepdim=True)
    worst = 0.0
    for i, row in enumerate(rows):
        a = set(full[row].tolist()) - {-1}
        b = set(split[row].tolist()) - {-1}
        for v in a ^ b:
            j = v - OFF_STRIDE * row
            gap = abs(float(logits[i, j]) - float(kth[i, 0]))
            if gap > float(tol[i, 0]):
                return False, gap / max(float(tol[i, 0]), 1e-30)
            worst = max(worst, gap / max(float(tol[i, 0]), 1e-30))
    return True, worst


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", (32, 64))
@pytest.mark.parametrize("split", ("kv_balanced_tp4", "kv_balanced_tp8", "unaligned"))
@pytest.mark.parametrize("chunk", (8192, 128))
def test_fused_topk_row_split(heads, split, chunk):
    from sglang.srt.layers.attention.dsa.utils import kv_balanced_row_bounds

    ks, ke, rb, keys = _ragged(REQS)
    rows = ks.numel()
    q, w, kv, sf = _inputs(rows, keys, heads, seed=11 + heads)
    if split == "unaligned":
        bounds = [0, 1, 333, 334, 777, rows]
    else:
        tp = int(split[-1])
        bounds = kv_balanced_row_bounds(
            torch.tensor([c for c, _ in REQS]), [r for _, r in REQS], rows, tp
        )
    stub = SimpleNamespace(index_topk=TOPK, _EXACT_FUSED_MAX_Q_CHUNK=chunk)
    pt = _page_table(REQS, seed=3)
    offsets = ks + OFF_STRIDE * torch.arange(rows, device="cuda", dtype=torch.int32)

    md_r = _metadata(offsets, False, pt, rb)
    full = _run(stub, q, w, kv, sf, ks, ke, md_r, [0, rows])
    full2 = _run(stub, q, w, kv, sf, ks, ke, md_r, [0, rows])
    part = _run(stub, q, w, kv, sf, ks, ke, md_r, bounds)
    assert (part != -7).all(), "a row was not written"

    rerun_order = int((full == full2).all(1).sum())
    order_eq = (full == part).all(1)
    set_eq = (full.sort(1).values == part.sort(1).values).all(1)
    bad = (~set_eq).nonzero().flatten().tolist()
    ok, worst = (True, 0.0)
    if bad:
        ok, worst = _swaps_within_tol(full, part, q, w, kv, sf, ks, ke, bad)
    print(
        f"\nROW_SPLIT heads={heads} split={split} bounds={bounds} chunk={chunk}: "
        f"rows={rows} rerun_order_eq={rerun_order} order_eq={int(order_eq.sum())} "
        f"set_eq={int(set_eq.sum())} set_diff_rows={len(bad)} "
        f"worst_swap_gap/tol={worst:.3g}"
    )
    assert ok, f"split changed a row's top-k beyond the split error ({worst:.3g} x tol)"

    # PAGED: out_offsets None (request-relative positions), then the page table
    # through token_to_batch_idx[row_lo : row_lo + rows].
    md_u = _metadata(None, False, pt, rb)
    md_p = _metadata(None, True, pt, rb)
    part_u = _run(stub, q, w, kv, sf, ks, ke, md_u, bounds)
    part_p = _run(stub, q, w, kv, sf, ks, ke, md_p, bounds)
    full_u = _run(stub, q, w, kv, sf, ks, ke, md_u, [0, rows])
    full_p = _run(stub, q, w, kv, sf, ks, ke, md_p, [0, rows])
    same = (part_u == full_u).all(1)
    assert torch.equal(part_p, _ref_paged(part_u, pt, rb)), "split PAGED transform"
    assert torch.equal(full_p, _ref_paged(full_u, pt, rb)), "unsplit PAGED transform"
    assert torch.equal(part_p[same], full_p[same])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
