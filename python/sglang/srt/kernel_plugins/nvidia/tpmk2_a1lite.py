"""a1-lite arm for SGLANG_PLMK2_BACK=2 (campaign, A/B stage): the decode attention hands its output to plmk-2's
fused back pair through a Lamport buffer instead of a plain store + PDL grid boundary.

Select with ``SGLANG_PLMK2_BACK=2 SGLANG_PLMK2_BACK_IMPL=sglang.srt.kernel_plugins.nvidia.tpmk2_a1lite`` (or the
``plmk2_back`` set_internal_state key = 2 on a server booted with the IMPL set). Coverage is the served
``SGLANG_PLMK2_BACK=1`` one:
  * 8 query heads per rank (TP8): plmk2_back_binding._ineligible (captured decode / verify,
    SGLANG_PLMK2_BACK_MIN_ROWS..16 rows, one-shot push plane); stock fallback = that mode's BackTc (on this module's
    runner);
  * 4 query heads per rank (TP16), only with SGLANG_PLMK3_BACK_H4=1 (as served): plmk3_tp_back._why (1-16 rows by
    default); stock fallback = plmk3_tp_back.run.
On those calls:
  * claims() (before the attention) prepares everything outside capture (BackLiteRunner per device and head count, the
    packed weights shared with the served arm, the BackTcLite and Lamport-attention kernels), then arms the NEXT fused
    fp8 sparse decode of exactly (rows, heads): sparse_mla_decode's fused branch then runs
    sparse_mla_decode_fp8_lamport into runner.att (phase from runner.tctr) and returns an unwritten placeholder;
  * run() (at the W_UV call; forward_mla launches nothing in between) runs BackTcLite (sgl-nvidia-mega
    glm5_4/sm103/persist/back_lite.py: W_UV + MXFP8 + o_proj + one-shot push, V CTAs polling att) when the arm was
    taken, else the served stock back pair on the plain attention output.
Arithmetic and pushed bytes are back_tc's; the attention values are the stock kernel's, so the step is bit-identical
to SGLANG_PLMK2_BACK=1. Anything a1-lite cannot take declines before the attention (claims leaves the arm unset).
Options are attnk-2's integration contract: o_wait, opref 24, backoff 0. Every rank logs one
"engaged: a1-lite: Lamport ... heads H rows R" note per (heads, rows) it hands off (the A/B asserts it per rank).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import (
    _jit_fp8_sparse_decode_lamport_module,
    _launch_config,
    lamport_arm,
    lamport_disarm,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import plmk2_back_binding as hb

logger = logging.getLogger(__name__)

HIDDEN = hb.HIDDEN
OPREF = 24
BACKOFF = 0

_bl: Any = None
_runners: Dict[Any, Any] = {}
_ready = set()
_pending: Optional[dict] = None
_skipped = set()
_broken = False
lite_calls = 0
stock_calls = 0


def _back_lite():
    global _bl
    if _bl is None:
        try:
            from sgl_nvidia_mega.glm5_4.sm103.persist import back_lite

            _bl = back_lite
        except ImportError as e:
            logger.warning("a1-lite: persist.back_lite is not importable (%s): stock BackTc only.", e)
            _bl = False
    return _bl or None


def _h4():
    from sglang.srt.kernel_plugins.nvidia import plmk3_tp_back

    return plmk3_tp_back


def _heads(module) -> Optional[int]:
    """8 (TP8) or 4 (TP16 with SGLANG_PLMK3_BACK_H4, as served), else None (not covered)."""
    h = getattr(module, "num_local_heads", None)
    if h == 8:
        return 8
    if h == 4 and envs.SGLANG_PLMK3_BACK_H4.get():
        return 4
    return None


def _ineligible(module, forward_batch, rows: int, gate, heads: int) -> Optional[str]:
    """The served arm's own gate at this head count."""
    if heads == 8:
        return hb._ineligible(module, forward_batch, rows, gate)
    return _h4()._why(module, forward_batch, rows, gate)


def _skip(why: str) -> None:
    if why not in _skipped:
        _skipped.add(why)
        logger.info("a1-lite: Lamport hand-off not armed (stock back pair runs): %s", why)


def _runner(device, heads: int):
    r = _runners.get((device, heads))
    if r is None:
        bl = _back_lite()
        if bl is None or hb._capturing():
            return None
        r = _runners[(device, heads)] = bl.BackLiteRunner(device, heads)
    return r


def _blobs(runner, module, heads: int):
    """The layer's packed (o_proj, W_UV) blobs, shared with the served arm's cache (packed at boot)."""
    cache = hb._packed if heads == 8 else _h4()._packed
    o_proj = module.o_proj
    key = (o_proj.weight.data_ptr(), module.w_vc.data_ptr())
    blobs = cache.get(key)
    if blobs is None:
        if hb._capturing():
            return None
        so = o_proj.weight_scale_inv_swizzled.view(torch.uint8).reshape(-1)
        blobs = runner.pack(o_proj.weight.view(torch.uint8), so, module.w_vc.transpose(1, 2))
        cache[key] = blobs
    return blobs


def _o_proj_mxfp8_path(module) -> bool:
    """forward_mla's use_o_proj_mxfp8 (gate checked by the caller): the condition under which it calls run()."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla as fm

    return not (
        fm._SGLANG_EXPERIMENTAL_LORA_OPTI
        or fm.kv_b_lora_correction(module) is not None
        or getattr(module, "_kimi_split_gguf_kv_b", False)
        or getattr(module, "use_deep_gemm_bmm", False)
        or fm._is_musa
        or module.w_vc.dtype != torch.bfloat16
    )


def _prepare(module, rows: int, heads: int):
    """The armed call's state, or the reason a1-lite cannot take it (str)."""
    if _broken:
        return "disabled after a protocol error"
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if not _o_proj_mxfp8_path(module):
        return "forward_mla would not reach the W_UV hook"
    if _back_lite() is None:
        return "back_lite not importable"
    device = module.o_proj.weight.device
    runner = _runner(device, heads)
    if runner is None:
        return "runner first seen while capturing"
    blobs = _blobs(runner, module, heads)
    if blobs is None:
        return "weights first seen while capturing"
    pl = hb._plane_args(device)
    if pl is None:
        return "push plane first seen while capturing"
    hpg, cluster = _launch_config(rows=rows, num_heads=heads)
    if hpg != 8:
        return f"attention launch config {(hpg, cluster)} at {rows} rows, {heads} heads"
    tok = 8 if rows <= 8 else 16
    mcast = pl["mc"] != 0
    key = (device, heads, tok, pl["world"], mcast, cluster)
    if key not in _ready:
        if hb._capturing():
            return f"heads {heads} tok {tok} cluster {cluster} first seen while capturing"
        bl = _back_lite()
        runner.kernel_lite(tok, bl.OUT_PUSH, pl["world"], mcast, True, OPREF, BACKOFF, False)
        runner.kernel(tok, bl.OUT_PUSH, pl["world"], mcast)
        _jit_fp8_sparse_decode_lamport_module(cluster, 1, "")
        _ready.add(key)
    return dict(module=module, rows=rows, heads=heads, runner=runner, blobs=blobs, pl=pl, tok=tok, mcast=mcast,
                cluster=cluster)


def claims(module, forward_batch, rows: int, attention_output_gate) -> bool:
    """The served arm's coverage; on it, arms the Lamport hand-off when a1-lite can take the call."""
    global _pending, _broken
    _pending = None
    if lamport_disarm():
        _broken = True
        logger.error("a1-lite: a Lamport attention ran without its BackTcLite consumer; a1-lite disabled.")
    heads = _heads(module)
    if heads is None:
        return False
    if _ineligible(module, forward_batch, rows, attention_output_gate, heads) is not None:
        return False
    try:
        st = _prepare(module, rows, heads)
    except Exception as e:  # noqa: BLE001
        st = f"prepare raised {type(e).__name__}: {e}"
    if isinstance(st, str):
        _skip(st)
        return True
    _pending = st
    lamport_arm(rows, heads, st["runner"].att, st["runner"].tctr)
    return True


def _stock8(module, x: torch.Tensor, forward_batch, attention_output_gate) -> Optional[torch.Tensor]:
    """SGLANG_PLMK2_BACK=1's run() at 8 heads on this module's runner (BackLiteRunner.run is BackRunner.run)."""
    global stock_calls
    rows = int(x.shape[0])
    why = hb._ineligible(module, forward_batch, rows, attention_output_gate)
    if why is not None:
        return hb.decline(why)
    if not (
        x.dim() == 3
        and tuple(x.shape[1:]) == (8, 512)
        and x.dtype == torch.bfloat16
        and x.stride(2) == 1
        and (x.stride(0) * 2) % 16 == 0
        and (x.stride(1) * 2) % 16 == 0
        and x.data_ptr() % 16 == 0
    ):
        return hb.decline(f"attention output {tuple(x.shape)} stride {tuple(x.stride())}")
    bl = _back_lite()
    if bl is None:
        return None
    device = x.device
    runner = _runner(device, 8)
    if runner is None:
        return None
    blobs = _blobs(runner, module, 8)
    if blobs is None:
        return None
    pl = hb._plane_args(device)
    if pl is None:
        return None
    tok = 8 if rows <= 8 else 16
    mcast = pl["mc"] != 0
    if (tok, bl.OUT_PUSH, pl["world"], mcast) not in runner._k:
        if hb._capturing():
            return None
        runner.kernel(tok, bl.OUT_PUSH, pl["world"], mcast)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    runner.run(tok, bl.OUT_PUSH, pl["world"], mcast, blobs[0], blobs[1], x, rows, peers=pl["peers"], mc=pl["mc"],
               actr=pl["actr"], slot_bytes=pl["slot_bytes"], rank=pl["rank"])
    push = module.o_proj_push
    module.o_proj_push = None
    push.plmk2_register(out, (x,))
    stock_calls += 1
    hb._note(f"a1-lite arm, stock BackTc (plain attention output), heads 8 rows {rows}, tok {tok}"
             f"{' multicast' if mcast else ''}")
    return out


def _stock(module, x: torch.Tensor, forward_batch, attention_output_gate) -> Optional[torch.Tensor]:
    global stock_calls
    heads = _heads(module)
    if heads == 8:
        return _stock8(module, x, forward_batch, attention_output_gate)
    if heads == 4:
        out = _h4().run(module, x, forward_batch, attention_output_gate)
        if out is not None:
            stock_calls += 1
            what = f"a1-lite arm, stock BackTc (plain attention output), heads 4 rows {int(x.shape[0])}"
            if what not in hb._engaged:  # plmk3_tp_back.run counted the call (hb.engaged_calls)
                hb._engaged.add(what)
                logger.info("plmk-2 fused back pair engaged: %s", what)
        return out
    return hb.decline(f"a1-lite arm: {getattr(module, 'num_local_heads', None)} local heads")


def run(module, attn_output: torch.Tensor, forward_batch, attention_output_gate) -> Optional[torch.Tensor]:
    global _pending, lite_calls
    st, _pending = _pending, None
    taken = lamport_disarm()
    if not taken:
        if st is not None:
            _skip(f"arm untaken by the attention at {int(attn_output.shape[0])} rows, {st['heads']} heads (not "
                  f"the fused fp8 decode)")
        return _stock(module, attn_output, forward_batch, attention_output_gate)
    if st is None or st["module"] is not module or st["rows"] != int(attn_output.shape[0]):
        raise RuntimeError("a1-lite: the Lamport attention's consumer is not this call")
    runner, pl, tok, mcast, rows = st["runner"], st["pl"], st["tok"], st["mcast"], st["rows"]
    bl = _back_lite()
    runner.run_lite(tok, bl.OUT_PUSH, pl["world"], mcast, st["blobs"][0], st["blobs"][1], rows, peers=pl["peers"],
                    mc=pl["mc"], actr=pl["actr"], slot_bytes=pl["slot_bytes"], rank=pl["rank"], o_wait=True,
                    opref=OPREF, backoff=BACKOFF)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=attn_output.device)
    push = module.o_proj_push
    module.o_proj_push = None
    push.plmk2_register(out, (attn_output, runner.att))
    lite_calls += 1
    hb._note(f"a1-lite: Lamport attention (cluster {st['cluster']}) -> BackTcLite W_UV + MXFP8 + o_proj + one-shot "
             f"push, heads {st['heads']} rows {rows}, tok {tok}{' multicast' if mcast else ''}, opref {OPREF}")
    return out
