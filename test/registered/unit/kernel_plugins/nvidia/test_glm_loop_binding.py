"""CPU checks of the GLM LoopLM megakernel view: the slot schedule matches the
model's own loop roles, and the per-forward accessors read the backend's ids."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.glm_loop import GLM_LOOP_ARCHITECTURE, resolve_glm_loop_layout
from sglang.srt.kernel_plugins.nvidia import binding as mb
from sglang.srt.kernel_plugins.nvidia import glm_loop_binding as gb
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

# prelude 0-1, cycle 0 at 2-4, cycle 1 at 5-7 (aliasing 2-4), coda 8-9
_LAYOUT = resolve_glm_loop_layout(
    SimpleNamespace(
        architectures=[GLM_LOOP_ARCHITECTURE],
        loop_prelude_layers=2,
        loop_layers=3,
        loop_cycles=2,
        loop_coda_layers=2,
    )
)
_SKIPS_TOPK = {1, 3, 6}


def _loop_model(hidden=8):
    layout = _LAYOUT
    layers = []
    for slot in range(layout.effective_layers):
        later = layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0
        prefix = layout.first_cycle_start + layout.loop_offset(slot) if later else None
        attn_mqa = SimpleNamespace(layer_id=slot, loop_prefix_layer_id=prefix)
        layers.append(
            SimpleNamespace(
                loop_region_entry=slot in layout.region_boundaries,
                self_attn=SimpleNamespace(
                    attn_mqa=attn_mqa,
                    rotary_emb=SimpleNamespace(mrope_section=[8, 12, 12]),
                ),
            )
        )
    return SimpleNamespace(
        loop_layout=layout,
        layers=layers,
        loop_state=SimpleNamespace(
            current_bank=SimpleNamespace(builder_layer_id=layout.cycle_starts[1])
        ),
        loop_damp_gates=torch.nn.ModuleList(
            [torch.nn.Linear(hidden, 1, bias=True) for _ in range(layout.cycles)]
        ),
        config=SimpleNamespace(loop_swa_window=128, index_share_for_mtp_iteration=True),
        start_layer=0,
        end_layer=layout.effective_layers,
    )


def _backend(**kw):
    pool = SimpleNamespace(WINDOW_SUB_POOL="swa", full_to_swa_index_mapping=None)
    return SimpleNamespace(token_to_kv_pool=pool, forward_metadata=None, **kw)


class TestGlmLoopView(CustomTestCase):
    def setUp(self):
        p = patch(
            "sglang.srt.configs.model_config.dsa_layer_skips_topk",
            lambda config, slot: slot in _SKIPS_TOPK,
        )
        p.start()
        self.addCleanup(p.stop)

    def test_forward_view_exposes_loop_view_only_for_loop_models(self):
        backend = _backend()
        top = SimpleNamespace(model=_loop_model())
        self.assertIsInstance(mb.ForwardView(backend, model=top).glm_loop, gb.GlmLoopView)
        self.assertIsNone(mb.ForwardView(backend).glm_loop)
        self.assertIsNone(
            mb.ForwardView(backend, model=SimpleNamespace(model=SimpleNamespace())).glm_loop
        )

    def test_slot_roles_follow_the_model_schedule(self):
        view = gb.GlmLoopView(_backend(), _loop_model())
        slots = {s.slot: s for s in view.slots}
        self.assertEqual(len(slots), _LAYOUT.effective_layers)
        # prelude: full indexer unless shared, no region role
        self.assertEqual(
            (slots[0].cycle, slots[0].runs_indexer, slots[0].region_entry, slots[0].gate),
            (-1, True, False, -1),
        )
        self.assertFalse(slots[1].runs_indexer)
        # cycle 0 entry opens the region: gate 0, nothing to blend yet
        s2 = slots[2]
        self.assertEqual(
            (s2.cycle, s2.offset, s2.region_entry, s2.blends, s2.gate, s2.prefix_layer_id),
            (0, 0, True, False, 0, -1),
        )
        self.assertTrue(s2.runs_indexer)
        self.assertFalse(slots[3].runs_indexer)
        # cycle 1 entry: blends cycle 0, gate 1, reads cycle 0's twin as prefix
        s5 = slots[5]
        self.assertEqual(
            (s5.cycle, s5.offset, s5.region_entry, s5.blends, s5.gate, s5.prefix_layer_id),
            (1, 0, True, True, 1, 2),
        )
        self.assertEqual((slots[6].physical, slots[6].prefix_layer_id), (3, 3))
        self.assertFalse(any(slots[s].runs_indexer for s in (5, 6, 7)))
        # coda entry commits the last cycle without a gate
        s8 = slots[8]
        self.assertEqual(
            (s8.cycle, s8.region_entry, s8.blends, s8.gate, s8.physical),
            (-1, True, True, -1, 5),
        )
        self.assertFalse(any(s.in_window_pool for s in slots.values()))

    def test_static_fields(self):
        model = _loop_model()
        view = gb.GlmLoopView(_backend(), model)
        self.assertEqual(view.window, 128)
        self.assertTrue(view.index_share_for_mtp_iteration)
        gates = view.damp_gates
        self.assertEqual(len(gates), 2)
        self.assertIs(gates[1][0], model.loop_damp_gates[1].weight)
        self.assertEqual(tuple(gates[0][0].shape), (1, 8))

    def test_window_pool_membership_reads_the_backend(self):
        backend = _backend(kv_layers=object())
        with patch.object(
            gb, "_in_window_pool", lambda b, attn: 5 <= attn.layer_id < 8
        ):
            view = gb.GlmLoopView(backend, _loop_model())
            self.assertEqual(
                [s.slot for s in view.slots if s.in_window_pool], [5, 6, 7]
            )

    def test_positions_prefer_mrope(self):
        batch = SimpleNamespace(
            positions=torch.arange(4), mrope_positions=torch.zeros(3, 4)
        )
        view = gb.GlmLoopView(_backend(), _loop_model(), batch)
        self.assertIs(view.positions(), batch.mrope_positions)
        batch.mrope_positions = None
        self.assertIs(view.positions(), batch.positions)

    def test_window_write_ids_prefer_capture_stable_metadata(self):
        ids = torch.tensor([7, 9])
        backend = _backend()
        backend.forward_metadata = SimpleNamespace(window_locs={"swa": ids})
        batch = SimpleNamespace(out_cache_loc=torch.tensor([1, 2]))
        view = gb.GlmLoopView(backend, _loop_model(), batch)
        self.assertIs(view.window_write_ids(), ids)

        backend.forward_metadata = None
        self.assertIsNone(view.window_write_ids())
        backend.token_to_kv_pool.full_to_swa_index_mapping = torch.arange(8)
        backend.token_to_kv_pool.translate_loc_from_full_to_swa = lambda loc: loc + 100
        self.assertEqual(view.window_write_ids().tolist(), [101, 102])


if __name__ == "__main__":
    unittest.main()
