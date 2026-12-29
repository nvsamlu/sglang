# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_DSA_DRAFT_EXTEND_NATIVE_MQA_LOGITS: draft extend scores its B x next_n rows through DeepGEMM's
native next_n kernel (one request of next_n rows, ctx lens = the full sequence length on every row, as the
backend builds them for target verify) instead of the split path (one request per row, each row's causal
length). The switch is exact only if every logit a row's top-k can see (positions below the row's causal
length) is bit-identical between the two, and the top-k over those positions picks the same set.
GLM-5.4: 32 index heads, top-k 2048; next_n = K + 1 for K3 / K5 / K7."""

import sys

import pytest
import torch

from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100_supported(),
    reason="DeepGEMM native next_n paged MQA logits: SM100 family",
)

TOPK = 2048


def _both(batch_size, next_n, num_heads, avg_ctx):
    import deep_gemm

    from sglang.kernels.ops.attention.dsa import (
        deepgemm_paged_mqa_logits_native,
        deepgemm_paged_mqa_logits_split,
    )
    from sglang.test.kernels.paged_mqa import (
        BLOCK_KV,
        HEAD_DIM,
        generate_paged_mqa_test_data,
    )

    max_model_len = max(avg_ctx * 2, 4096)
    data = generate_paged_mqa_test_data(
        batch_size, next_n, num_heads, avg_ctx, max_model_len
    )
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    ctx = data["context_lens"]
    rows = batch_size * next_n
    q_rows = data["q_fp8"].reshape(rows, num_heads, HEAD_DIM)
    block_tables_rows = data["block_table"].repeat_interleave(next_n, dim=0)

    # native: the backend's dg_native_verify layout (cache_seqlens expanded over next_n)
    native_lens = ctx.view(-1, 1).expand(-1, next_n).contiguous()
    native = deepgemm_paged_mqa_logits_native(
        deep_gemm.fp8_paged_mqa_logits,
        q_rows,
        data["kv_fused"],
        data["weights"],
        native_lens,
        block_tables_rows,
        deep_gemm.get_paged_mqa_logits_metadata(native_lens, BLOCK_KV, num_sms),
        max_model_len,
        q_offset=rows,
        B=batch_size,
        next_n=next_n,
    )
    # split: today's draft-extend path, one request per row at its causal length
    row_lens = (
        ctx.unsqueeze(-1)
        - next_n
        + torch.arange(1, next_n + 1, device=ctx.device, dtype=torch.int32)
    ).reshape(-1, 1).contiguous()
    split = deepgemm_paged_mqa_logits_split(
        deep_gemm.fp8_paged_mqa_logits,
        q_rows,
        data["kv_fused"],
        data["weights"],
        row_lens,
        block_tables_rows,
        deep_gemm.get_paged_mqa_logits_metadata(row_lens, BLOCK_KV, num_sms),
        max_model_len,
        q_offset=rows,
    )
    torch.cuda.synchronize()
    return native, split, row_lens.view(-1)


@pytest.mark.parametrize("next_n", [4, 6, 8])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 16, 32])
@pytest.mark.parametrize("avg_ctx", [3000, 40000, 160000])
def test_native_draft_extend_logits_match_split(next_n, batch_size, avg_ctx):
    native, split, row_lens = _both(batch_size, next_n, 32, avg_ctx)
    width = min(native.shape[1], split.shape[1])
    pos = torch.arange(width, device=native.device)
    valid = pos.unsqueeze(0) < row_lens.unsqueeze(1)
    a = native[:, :width].float()
    b = split[:, :width].float()
    mismatched = ((a != b) & valid).sum().item()
    max_abs = ((a - b).abs() * valid).max().item() if valid.any() else 0.0
    print(
        f"next_n {next_n} B {batch_size} ctx {avg_ctx}: valid {valid.sum().item()} "
        f"mismatched {mismatched} max_abs {max_abs:.3e}"
    )
    assert mismatched == 0, (mismatched, max_abs)
    # top-k over each row's valid positions picks the same set
    neg = torch.finfo(torch.float32).min
    k = min(TOPK, width)
    ta = torch.topk(a.masked_fill(~valid, neg), k, dim=1).indices.sort(dim=1).values
    tb = torch.topk(b.masked_fill(~valid, neg), k, dim=1).indices.sort(dim=1).values
    assert torch.equal(ta, tb)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
