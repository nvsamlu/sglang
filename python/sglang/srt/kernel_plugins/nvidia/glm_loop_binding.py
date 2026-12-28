"""GLM LoopLM (GLM-5.4) view for a megakernel: the loop's slot schedule, its
damp gates and the dual-bank attention's per-forward inputs, read from the
model and the running DSA backend under names a megakernel can rely on.

``ForwardView.glm_loop`` returns it for a GLM LoopLM target and None for any
other model (the NextN draft included: its single layer is plain DSA). Every
per-forward accessor calls the same code the model's own forward runs, so a
megakernel that fills a slot through it reads exactly what the stock slot
would have read; called inside a captured step, the tensors it returns are the
ones the graph replays.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import msgspec
import torch


class GlmLoopSlotView(msgspec.Struct, frozen=True):
    """One effective slot's role in the loop schedule.

    ``cycle`` is -1 for a prelude or coda slot. ``prefix_layer_id`` is the
    layer whose KV a later-cycle slot reads as its prefix bank (cycle 0's twin)
    and -1 otherwise. ``gate`` is the damp gate a region entry computes beta
    with, -1 when it computes none; ``blends`` says whether it commits the
    previous region (``x + beta * (z - x)``) before that.
    """

    slot: int
    physical: int
    cycle: int
    offset: int
    layer_id: int
    prefix_layer_id: int
    in_window_pool: bool
    runs_indexer: bool
    region_entry: bool
    blends: bool
    gate: int


def _in_window_pool(backend: Any, attn: Any) -> bool:
    from sglang.srt.layers.attention.dsa import dsa_loop

    return bool(dsa_loop._in_window_pool(backend, attn))


def _loop_model(model: Any) -> Optional[Any]:
    """The GlmLoopModel inside ``model``, or None for any other model."""
    for candidate in (model, getattr(model, "model", None)):
        if candidate is not None and getattr(candidate, "loop_layout", None) is not None:
            if hasattr(candidate, "layers") and hasattr(candidate, "loop_state"):
                return candidate
    return None


def glm_loop_view(
    backend: Any, model: Any, forward_batch: Any = None
) -> Optional["GlmLoopView"]:
    inner = _loop_model(model)
    if inner is None:
        return None
    return GlmLoopView(backend, inner, forward_batch)


class GlmLoopView:
    """The running forward's GLM LoopLM schedule and dual-bank inputs."""

    def __init__(self, backend: Any, loop_model: Any, forward_batch: Any = None):
        self._backend = backend
        self._model = loop_model
        self._forward_batch = forward_batch

    # ---- static: fixed once the model is loaded ----------------------------

    @property
    def layout(self) -> Any:
        """The model's ``GlmLoopLayout`` (prelude, cycles, coda, slot maps)."""
        return self._model.loop_layout

    @property
    def window(self) -> int:
        """The current bank's causal window, in tokens (``loop_swa_window``)."""
        return int(self._model.config.loop_swa_window)

    @property
    def index_topk(self) -> int:
        from sglang.srt.configs.model_config import get_dsa_index_topk

        return int(get_dsa_index_topk(self._model.config))

    @property
    def index_share_for_mtp_iteration(self) -> bool:
        return bool(getattr(self._model.config, "index_share_for_mtp_iteration", False))

    @property
    def start_layer(self) -> int:
        return int(self._model.start_layer)

    @property
    def end_layer(self) -> int:
        return int(self._model.end_layer)

    def slot(self, slot: int) -> GlmLoopSlotView:
        from sglang.srt.configs.model_config import dsa_layer_skips_topk

        layout = self.layout
        layer = self._model.layers[slot]
        attn = layer.self_attn.attn_mqa
        is_loop = layout.cycles > 1 and layout.is_loop_slot(slot)
        cycle = layout.cycle_index(slot) if is_loop else -1
        offset = layout.loop_offset(slot) if is_loop else 0
        region_entry = bool(getattr(layer, "loop_region_entry", False))
        gates = region_entry and slot < layout.first_coda_slot
        prefix = getattr(attn, "loop_prefix_layer_id", None)
        kv_layers = getattr(self._backend, "kv_layers", None)
        return GlmLoopSlotView(
            slot=slot,
            physical=int(layout.effective_to_physical[slot]),
            cycle=cycle,
            offset=offset,
            layer_id=int(attn.layer_id),
            prefix_layer_id=-1 if prefix is None else int(prefix),
            in_window_pool=kv_layers is not None and _in_window_pool(self._backend, attn),
            runs_indexer=cycle <= 0 and not dsa_layer_skips_topk(self._model.config, slot),
            region_entry=region_entry,
            blends=region_entry and slot != layout.first_cycle_start,
            gate=layout.cycle_index(slot) if gates else -1,
        )

    @property
    def slots(self) -> Tuple[GlmLoopSlotView, ...]:
        """Every slot this rank runs, ``start_layer`` to ``end_layer``."""
        return tuple(self.slot(s) for s in range(self.start_layer, self.end_layer))

    @property
    def damp_gates(self) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """Per cycle, the damp gate's ``(weight [1, H], bias [1])``;
        ``beta = sigmoid(gate(rms_norm(x)))`` with a parameter-free RMSNorm at
        torch's default eps (see ``glm_loop.damp_beta``)."""
        gates = self._model.loop_damp_gates
        if gates is None:
            return ()
        return tuple((gate.weight, gate.bias) for gate in gates)

    def rotary_emb(self, slot: int) -> Any:
        """The slot's rotary module (MRoPE when the config has mrope_section)."""
        return self._model.layers[slot].self_attn.rotary_emb

    # ---- per forward ------------------------------------------------------

    def _batch(self, forward_batch: Any) -> Any:
        batch = forward_batch if forward_batch is not None else self._forward_batch
        if batch is None:
            raise ValueError("GlmLoopView: this accessor needs a forward batch")
        return batch

    def positions(self, forward_batch: Any = None) -> torch.Tensor:
        """The rotary positions the target's slots rotate with: MRoPE's
        ``[3, R]`` when enabled, else the 1-D positions."""
        batch = self._batch(forward_batch)
        mrope = getattr(batch, "mrope_positions", None)
        rope = self.rotary_emb(self.start_layer)
        if mrope is not None and getattr(rope, "mrope_section", None):
            return mrope
        return batch.positions

    def window_write_ids(self, forward_batch: Any = None) -> Optional[torch.Tensor]:
        """The batch's write ids in the window sub-pool (one per row), as a
        later-cycle slot's KV store uses them; None when no slot keeps its KV
        in a window sub-pool. Reads the capture-stable ids the backend put in
        its metadata when it has them."""
        batch = self._batch(forward_batch)
        pool = self._backend.token_to_kv_pool
        name = getattr(pool, "WINDOW_SUB_POOL", None)
        metadata = getattr(self._backend, "forward_metadata", None)
        locs = getattr(metadata, "window_locs", None) if metadata is not None else None
        if locs:
            if name is not None and name in locs:
                return locs[name]
            if len(locs) == 1:
                return next(iter(locs.values()))
        if name is None or getattr(pool, "full_to_swa_index_mapping", None) is None:
            return None
        return pool.translate_loc_from_full_to_swa(batch.out_cache_loc)

    def kv_write_loc(self, layer_id: int, loc: Any) -> Any:
        """``loc`` (a ``KVWriteLoc``) as ``layer_id``'s KV store takes it:
        bundled with its window sub-pool ids for a window slot."""
        from sglang.srt.layers.attention.dsa import dsa_loop

        attn = self._attn_of_layer(layer_id)
        return dsa_loop.kv_write_loc(self._backend, layer=attn, loc=loc)

    def current_bank_window(
        self,
        *,
        num_rows: int,
        dtype: torch.dtype = torch.int32,
        leading_in_range: bool = True,
        forward_batch: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(slots [R, window], valid_rows [R], lengths [R] int32)`` of the
        current bank every later-cycle slot attends, in the window sub-pool's
        id space, built by the stock path's builder and shared with it for the
        rest of the forward. ``leading_in_range`` is the trtllm-gen order
        (in-range slots first); False is FlashMLA's ascending window."""
        from sglang.srt.layers.attention.dsa import dsa_loop

        layout = self.layout
        if layout.cycles <= 1:
            raise ValueError("GLM LoopLM with one cycle has no current bank")
        builder = self._model.loop_state.current_bank.builder_layer_id
        attn = self._attn_of_layer(
            builder if builder is not None else layout.cycle_starts[1]
        )
        return dsa_loop._current_bank_window(
            self._backend,
            layer=attn,
            forward_batch=self._batch(forward_batch),
            num_rows=num_rows,
            dtype=dtype,
            leading_in_range=leading_in_range,
        )

    def bank_key_buffer(self, layer_id: int) -> torch.Tensor:
        """``layer_id``'s KV as its bank reads it: the window sub-pool's
        tensor for a window slot, the full pool's otherwise."""
        return self._backend.kv_layers.read(layer_id).key()

    def bank_rows(self, layer_id: int, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(paged kv, row ids)`` of ``slots`` in ``layer_id``'s bank as the
        raw-FP8 sparse kernels address them (``dsa_loop._bank_rows``)."""
        row_cache = self._backend.sparse_rows(self.bank_key_buffer(layer_id))
        return row_cache.paged, row_cache.row_ids(slots)

    def _attn_of_layer(self, layer_id: int) -> Any:
        for slot in range(self.start_layer, self.end_layer):
            attn = self._model.layers[slot].self_attn.attn_mqa
            if int(attn.layer_id) == int(layer_id):
                return attn
        raise KeyError(f"GLM LoopLM: no slot on this rank has layer_id {layer_id}")
