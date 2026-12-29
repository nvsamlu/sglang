"""Binding of mtpk-1's fused MTP draft tail (b1) into the EAGLE chain draft (campaign, A/B stage).

``SGLANG_MTPK_DRAFT_TAIL=1``: on a topk-1 greedy chain draft step at ONE row (B1 decode), one kernel
(``sgl_nvidia_mega.glm5_4.sm103.draft_tail.tail.DraftTail``) runs this rank's vocabulary-shard LM-head GEMV, the
argmax over the shard, the cross-rank (value, index) exchange (one 64-bit multimem store per rank into a symmetric
buffer, polled locally), and the commit (top-1 index, topk_p = 1, the draft_tokens column, positions + 1, M-RoPE + 1),
in place of bf16_gemv_small_m -> multimem logits all-gather -> cast to FP32 -> draft_topk1_postprocess.

Numerics: bit-identical draft tokens. The per-row reduction is bf16_gemv_small_m's (lane l: k = s * 256 + l * 8 + i,
fma.rn from 0, butterfly 16..1, round to BF16); keys order FP32(bf16 logit) with NaN -> -1e30, -0 -> +0, columns >=
the valid vocabulary -> -inf and the lowest index on ties, as draft_topk1_postprocess's split argmax.

Probabilistic drafting (mtpk-2, Q10: --speculative-use-rejection-sampling, a sampled row with top_k > 1 and T > 0):
the same launch runs the kernel's Gumbel mode, X = argmax_g (l_g / T + G_g) with G_g = -log(-log u_g), u_g from
Philox4x32-10 on (g, position, draft step) keyed by the row's seed (sampling_seeds[0], else a per-draft fresh device
seed), an exact draw from softmax(l / T) that decomposes over vocab shards (the noise of column g depends only on g;
mtpk-1 d2: chi2 over 15 cases x 2^21 draws). The kernel also stores this rank's bf16 logit shard of the step, and after
the draft loop ONE all-gather of the steps' shards + the stock crop / FP32 cast / invalid-vocab mask / sampling_softmax
(temperature) builds every step's q at once: q is computed from the same bf16 logits with the same kernels as stock's
per-step sample_draft_proposal, so the verify's accept test sees exactly the distribution X was drawn from. A greedy
row (top_k <= 1) takes the argmax, as sample_draft_proposal. topk_p is 1.0 (a topk-1 chain never ranks by it).

Engages only for: CUDA, TP > 1 in one NVLink domain with a multicast mapping, a bf16 [rows, 6144] LM-head shard with
no added / padded vocabulary, no logit scale / softcap / fp32 LM head / LoRA / DP-attention gather, one row, a draft
decode step whose consumer opted in (eagle_worker_v2.draft_forward sets ``forward_batch.mtpk_tail_ok``: a greedy topk-1
chain built in place, or a probabilistic topk-1 chain). Anything else runs stock. The runtime key
``set_internal_state mtpk2_draft_tail`` (0/1) flips the env and recaptures the draft graphs (boot with the env present). The env is read each time a draft step is built (eager or CUDA-graph capture), so a same-server A/B
flips it and recaptures the draft graphs (minlat's ``set_internal_state mlt`` bit 3 with
``SGLANG_MLT_BIT3_ENV=SGLANG_MTPK_DRAFT_TAIL``). The symmetric buffer, the workspace and the compiled kernel are built
at bind time when the variable is present at all (``0`` or ``1``); absent, nothing is built.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

ENV = "SGLANG_MTPK_DRAFT_TAIL"
K = 6144
NC, D, OPT = 6, 3, 0  # consumer warps, ring stages per consumer, kernel options (PDL launch on)

engaged_calls = 0  # draft steps built on the fused tail (eager calls + captures), for A/B logs
engaged_prob_calls = 0  # of which probabilistic (Gumbel) steps
bound: "Optional[DraftTailBinding]" = None  # this process's binding (draft_forward's probabilistic chain reads it)
# Set by eagle_worker_v2.draft_forward around its step loop, read by the draft LogitsProcessor. A module flag, not
# a ForwardBatch attribute: the model runner hands the model a rebuilt batch (EagerRunner.load_batch copies the
# live batch into its static buffers), which drops attributes the dataclass does not declare.
draft_tail_ok = False


def requested() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def present() -> bool:
    return ENV in os.environ


class DraftTailBinding:
    """One per process: the draft model's LM-head shard, the TP group's exchange buffer and the kernel runner."""

    def __init__(self, weight: torch.Tensor, vocab_start: int, valid_vocab: int, group: Any, device,
                 lp: Any = None, prob: bool = False, max_steps: int = 0):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from sgl_nvidia_mega.glm5_4.sm103.draft_tail.tail import DraftTailRunner

        self.weight = weight
        self.vocab_start = int(vocab_start)
        self.vocab_size = int(valid_vocab)
        self.group = group
        self.world = group.world_size
        self.rank = group.rank_in_group
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty((3 * self.world,), dtype=torch.int64, device=device)
        self.hdl = symm_mem.rendezvous(self.buf, group=group.device_group)
        if self.hdl.multicast_ptr == 0:
            raise RuntimeError("no multicast mapping")
        self.buf.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=group.cpu_group)
        self.mc = int(self.hdl.multicast_ptr)
        self.uc = int(self.hdl.buffer_ptrs[self.rank])
        self.peers = torch.tensor(list(self.hdl.buffer_ptrs), dtype=torch.int64, device=device)
        self.align = torch.zeros(1, dtype=torch.float32, device=device)
        self.runner = DraftTailRunner(device)
        # probabilistic mode (mtpk-2): the LogitsProcessor (gatherer, crop / cast / mask), the steps' logit shards and
        # a device seed for unseeded rows
        self.lp = lp
        self.prob = bool(prob) and lp is not None and max_steps > 0
        self.lout = None
        self.seed_buf = None
        if self.prob:
            self.lout = torch.empty((max_steps, weight.shape[0]), dtype=torch.bfloat16, device=device)
            self.seed_buf = torch.zeros(1, dtype=torch.int64, device=device)
            self.topk_buf = torch.full((1,), 2, dtype=torch.int32, device=device)
        # compile now (never inside a stream capture) and run one aligned launch on every rank (per mode)
        self.runner.kernel(self.world, NC, D, False, True, False, OPT)
        x = torch.zeros((1, K), dtype=torch.bfloat16, device=device)
        tok = torch.zeros(1, dtype=torch.int64, device=device)
        self._launch(x, tok, None, None, None, None)
        if self.prob:
            self.runner.kernel(self.world, NC, D, True, True, False, OPT)
            temp = torch.ones(1, dtype=torch.float32, device=device)
            pos = torch.zeros(1, dtype=torch.int64, device=device)
            self._launch(x, tok, None, None, pos, None, prob=True, temp=temp, topk=self.topk_buf,
                         seed=self.seed_buf, step=1, lout=self.lout[0])
        torch.cuda.synchronize(device)
        dist.barrier(group=group.cpu_group)

    def _launch(self, x, tok, topp, dtok, pos, mrope, *, prob=False, temp=None, topk=None, seed=None, step=0,
                lout=None):
        if not torch.cuda.is_current_stream_capturing():
            # Out of a graph nothing lines the ranks up before the exchange poll; a collective parks the early
            # ranks' streams (a captured draft step's MTP-layer all-reduce does this in the graph).
            self.group.all_reduce(self.align)
        self.runner.run(
            x, self.weight, gbase=self.vocab_start, valid=self.vocab_size, tok=tok, world=self.world,
            rank=self.rank, mc=self.mc, uc=self.uc, peers=self.peers, topp=topp, dtok=dtok, pos=pos, mrope=mrope,
            lout=lout, temp=temp, topk=topk, seed=seed, step=step, nc=NC, d=D, prob=prob, mcast=True, opt=OPT)

    def eligible(self, hidden: torch.Tensor, lm_head: Any) -> bool:
        return (
            hidden.dim() == 2
            and hidden.shape[0] == 1
            and hidden.shape[1] == K
            and hidden.is_cuda
            and getattr(lm_head, "weight", None) is not None
            and lm_head.weight.data_ptr() == self.weight.data_ptr()
        )

    def step(self, hidden: torch.Tensor, positions: torch.Tensor, draft_tokens: torch.Tensor, column: int,
             mrope: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """hidden [1, 6144] (the LM-head input) -> (topk_p [1, 1] = 1.0, topk_index [1, 1]); writes
        draft_tokens[:, column], positions + 1 and (mrope [3, 1] given) M-RoPE + 1, as draft_topk1_postprocess."""
        global engaged_calls
        assert positions.dtype == torch.int64 and positions.numel() == 1 and positions.is_contiguous()
        assert draft_tokens.dtype == torch.int64 and draft_tokens.stride(1) == 1 and draft_tokens.shape[0] == 1
        if mrope is not None:
            assert mrope.shape == (3, 1) and mrope.dtype == torch.int64
        x = hidden if (hidden.dtype == torch.bfloat16 and hidden.is_contiguous()) else (
            hidden.to(torch.bfloat16).contiguous())
        topk_p = torch.empty((1, 1), dtype=torch.float32, device=hidden.device)
        topk_index = torch.empty((1, 1), dtype=torch.int64, device=hidden.device)
        self._launch(x, topk_index.view(-1), topk_p.view(-1), draft_tokens[:, column], positions, mrope)
        engaged_calls += 1
        return topk_p, topk_index

    def prob_eligible(self, sampling_info: Any) -> bool:
        temps = getattr(sampling_info, "temperatures", None)
        top_ks = getattr(sampling_info, "top_ks", None)
        return (
            self.prob
            and temps is not None
            and temps.is_cuda
            and temps.numel() == 1
            and temps.dtype == torch.float32
            and top_ks is not None
            and top_ks.is_cuda
            and top_ks.numel() == 1
            and top_ks.dtype == torch.int32
        )

    def new_draft_seed(self, sampling_info: Any) -> torch.Tensor:
        """The Gumbel key of this draft: the row's seed when seeded (deterministic draws per seed, position and
        step, as stock's seeded sampling), else fresh device randomness per draft (graph-safe: torch's generator
        advances its Philox offset at every replay)."""
        seeds = getattr(sampling_info, "sampling_seeds", None)
        if seeds is not None and seeds.is_cuda and seeds.numel() >= 1:
            self.seed_buf.copy_(seeds.reshape(-1)[:1].to(torch.int64))
        else:
            self.seed_buf.random_()
        return self.seed_buf

    def step_prob(self, hidden: torch.Tensor, positions: torch.Tensor, sampling_info: Any, step_index: int,
                  mrope: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Probabilistic draft step i (0-based): X ~ softmax(l / T) by Gumbel-max (argmax for a greedy row), this
        rank's logit shard into lout[i], positions + 1 (and M-RoPE + 1). q comes from build_q after the loop."""
        global engaged_calls, engaged_prob_calls
        assert positions.dtype == torch.int64 and positions.numel() == 1 and positions.is_contiguous()
        if mrope is not None:
            assert mrope.shape == (3, 1) and mrope.dtype == torch.int64
        x = hidden if (hidden.dtype == torch.bfloat16 and hidden.is_contiguous()) else (
            hidden.to(torch.bfloat16).contiguous())
        topk_p = torch.empty((1, 1), dtype=torch.float32, device=hidden.device)
        topk_index = torch.empty((1, 1), dtype=torch.int64, device=hidden.device)
        self._launch(x, topk_index.view(-1), topk_p.view(-1), None, positions, mrope, prob=True,
                     temp=sampling_info.temperatures, topk=sampling_info.top_ks, seed=self.seed_buf,
                     step=step_index + 1, lout=self.lout[step_index])
        engaged_calls += 1
        engaged_prob_calls += 1
        return topk_p, topk_index

    def build_q(self, n_steps: int, temperatures: torch.Tensor) -> torch.Tensor:
        """q of the first n_steps probabilistic steps, [n_steps, vocab] FP32: one all-gather of the shards, then
        the stock _finish_logits crop / FP32 cast / invalid-vocab mask and sampling_softmax(l, temperatures)."""
        lp = self.lp
        gathered = lp._logits_gatherer(self.lout[:n_steps])
        logits = gathered[:, : lp.vocab_size].float()
        logits = lp._mask_invalid_vocab_columns(logits)
        return softmax_rows_as_single(logits, temperatures)


def softmax_rows_as_single(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    """sampling_softmax(l / T) of every row of ``logits`` [n, vocab] (one request's n draft steps, one temperature),
    each row bit for bit as a one-row sampling_softmax call computes it (stock sample_draft_proposal runs one row per
    draft step): the JIT softmax is launched once with its ONE-row configuration (cluster split, threads, vectors per
    thread) over the n rows, so every row keeps the one-row reduction order. Falls back to n one-row calls."""
    from sglang.kernels.ops import sampling as sampling_ops

    n = logits.shape[0]
    temps = temperatures.reshape(-1)[:1]
    if logits.is_cuda and sampling_ops._use_jit_softmax():
        from sglang.kernels.ops.sampling import softmax_jit

        if softmax_jit.can_softmax(logits, None):
            out = torch.empty_like(logits, dtype=torch.float32)
            cluster_size, module = softmax_jit._precompile(logits.dtype, logits.shape[1])(1)
            module.softmax(logits, out, temps, n, cluster_size)
            return out
    return torch.cat(
        [sampling_ops.softmax(logits[j : j + 1], temperatures=temps.reshape(1, 1)) for j in range(n)], dim=0
    )


def bind_mtpk_draft_tail(draft_runner: Any, *, supported: bool, prob: bool = False, max_steps: int = 0) -> None:
    """Attach the binding to the draft model's LogitsProcessor (``lp.mtpk_tail``) when ``SGLANG_MTPK_DRAFT_TAIL`` is
    present and every static condition holds; called once on every rank before any draft graph capture."""
    if not present() or not supported or not torch.cuda.is_available():
        return
    model = getattr(draft_runner, "model", None)
    if model is None:
        return
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    processors = [m for m in model.modules() if isinstance(m, LogitsProcessor)]
    lm_head = getattr(model, "lm_head", None)
    reason = None
    if len(processors) != 1:
        reason = f"{len(processors)} logits processors"
    elif not isinstance(lm_head, VocabParallelEmbedding) or hasattr(lm_head, "set_lora"):
        reason = "lm_head is not a plain VocabParallelEmbedding"
    else:
        lp = processors[0]
        w = lm_head.weight
        idx = lm_head.shard_indices
        if not (w.dtype == torch.bfloat16 and w.is_contiguous() and w.dim() == 2 and w.shape[1] == K):
            reason = f"weight {tuple(w.shape)} {w.dtype}"
        elif idx.num_added_elements_padded != 0 or getattr(idx, "num_added_elements", 0) != 0:
            reason = "added / padded vocabulary"
        elif not (lp.do_tensor_parallel_all_gather and not lp.use_attn_tp_group
                  and not lp.do_tensor_parallel_all_gather_dp_attn and not lp.use_tp_lm_head_all_to_all
                  and lp._lm_head_vp_group is None and not lp.return_full_logits):
            reason = "logits layout (attn-TP / DP gather / all-to-all / vocab-parallel / full logits)"
        elif lp.final_logit_softcapping is not None or lp.use_fp32_lm_head or lp.use_fp32_lm_head_output:
            reason = "softcap / fp32 LM head"
        elif lp.logit_scale not in (None, 1, 1.0) or lp.rl_on_policy_target is not None:
            reason = "logit scale / RL on-policy target"
        elif getattr(lp, "beam_trie_output_head", None) is not None:
            reason = "beam trie head"
    if reason is not None:
        logger.info("mtpk draft tail not bound: %s", reason)
        return
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.speculative.sharded_verify import _tp_group_in_one_nvlink_domain

    group = get_tp_group()
    device = lm_head.weight.device
    if group.world_size <= 1 or not _tp_group_in_one_nvlink_domain(group, device):
        logger.info("mtpk draft tail not bound: TP %d outside one NVLink domain", group.world_size)
        return
    valid = lp.vocab_size if lp.valid_vocab_size is None else lp.valid_vocab_size
    try:
        binding = DraftTailBinding(lm_head.weight, idx.org_vocab_start_index, valid, group, device, lp=lp,
                                   prob=prob, max_steps=max_steps)
    except Exception as e:  # every rank sees the same failure (rendezvous / multicast / compile)
        logger.warning("mtpk draft tail not bound: %s: %s", type(e).__name__, e)
        return
    lp.mtpk_tail = binding
    global bound
    bound = binding
    logger.info(
        "mtpk draft tail bound: TP %d rank %d, shard rows %d from %d, valid vocab %d, prob %s (steps %d), %s=%s "
        "(read per draft build)", binding.world, binding.rank, lm_head.weight.shape[0], binding.vocab_start, valid,
        binding.prob, max_steps, ENV, os.environ.get(ENV))
