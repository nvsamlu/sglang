"""Prefill admission groups requests by input format and multi-item scoring mode."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False
    session = None

    def __init__(
        self,
        holds_row,
        rid=None,
        input_len=0,
        prefix_len=0,
        input_embeds=None,
        bidir_prefix_len=-1,
    ):
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = prefix_len
        self.prefix_len = prefix_len
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None
        self.input_embeds = input_embeds
        self.bidir_prefix_len = bidir_prefix_len

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.can_run_list = []
        self.counted_reqs = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0
        self.chunked_req_waits = False

    def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
        self._admit(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size, *, match):
        match.keep()
        self._admit(req)
        return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, running, final_chunk, waiting, adder_class=_Adder):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.schedule_planner.next_chunk_tokens.return_value = 8192
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.page_size = 1
        s.tree_cache = RadixCache.create_simulated()
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.tree_cache.token_to_kv_pool_allocator = s.token_to_kv_pool_allocator
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def test_prefill_keeps_input_embeds_separate_from_token_ids(self):
        for first_embeds, bidir_len, resumed in (
            (True, 2, False),
            (False, 2, False),
            (True, -1, False),
            (False, -1, True),
        ):
            with self.subTest(
                first_embeds=first_embeds, bidir_len=bidir_len, resumed=resumed
            ):

                def request(rid, embeds):
                    return _Req(
                        holds_row=resumed and rid == "first",
                        rid=rid,
                        input_len=2 if embeds else 3,
                        input_embeds=[[0.1, 0.2]] * 2 if embeds else None,
                        bidir_prefix_len=-1 if embeds else bidir_len,
                    )

                first = request("first", first_embeds)
                second = request("second", not first_embeds)
                third = request("third", first_embeds)
                self._assert_separate_batches(first, second, third, resumed=resumed)

    def test_mis_delimiters_required_on_all_or_no_prefill_rows(self):
        for first_mis in (True, False):
            with self.subTest(first_mis=first_mis):
                first = _Req(holds_row=False, rid="first", input_len=4)
                second = _Req(holds_row=False, rid="second", input_len=4)
                third = _Req(holds_row=False, rid="third", input_len=4)
                first.multi_item_delimiter_indices = [1, 3] if first_mis else None
                second.multi_item_delimiter_indices = None if first_mis else [1, 3]
                third.multi_item_delimiter_indices = first.multi_item_delimiter_indices
                self._assert_separate_batches(first, second, third, enable_mis=True)

    def _assert_separate_batches(
        self, first, second, third, *, enable_mis=False, resumed=False
    ):
        s = self._scheduler(
            running=[],
            final_chunk=first,
            waiting=[second, third],
        )
        if not resumed:
            move(items=[first], dst=s.waiting_queue, at=0)

        def capture(can_run_list, *_args, **_kwargs):
            raise _BatchBuilt([r.rid for r in can_run_list])

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS, enable_mis=enable_mis
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )
        self.assertEqual(built.exception.args[0], ["first", "third"])
        self.assertEqual(list(s.waiting_queue), [second])

    def test_size_class_share_passes_over_what_it_does_not_allow(self):
        """SGLANG_PREFILL_SHARE_SMALL_TOKENS: the resumed chunk takes the planner's
        shared size and the scan admits only what `allows` lets through, passing
        over the others instead of stopping; off, the stock chunk cap is used."""
        from sglang.srt.environ import envs

        class _ShareAdder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = 8192

            def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
                self._admit(req)
                self.rem_chunk_tokens -= chunk_tokens
                return req  # unfinished

        for share in (0, 4096):
            with self.subTest(share=share):
                chunk = _Req(holds_row=True, rid="chunk", input_len=64)
                big = _Req(holds_row=False, rid="big", input_len=8)
                small1 = _Req(holds_row=False, rid="small1", input_len=4)
                small2 = _Req(holds_row=False, rid="small2", input_len=4)
                s = self._scheduler(
                    running=[],
                    final_chunk=chunk,
                    waiting=[big, small1, small2],
                    adder_class=_ShareAdder,
                )
                s.schedule_planner.share_chunk_tokens.return_value = (
                    6000,
                    lambda req, rem: req.rid != "big" and rem >= 4,
                )

                def capture(can_run_list, *_args, **_kwargs):
                    raise _BatchBuilt([r.rid for r in can_run_list])

                with (
                    envs.SGLANG_PREFILL_SHARE_SMALL_TOKENS.override(share),
                    get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
                    patch.object(ScheduleBatch, "init_new", side_effect=capture),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    with self.assertRaises(_BatchBuilt) as built:
                        s._get_new_batch_prefill_raw(
                            prefill_delayer_single_pass=None,
                            running_batch=ScheduleBatch(reqs=[]),
                        )
                if share:
                    s.schedule_planner.next_chunk_tokens.assert_not_called()
                    kwargs = s.schedule_planner.share_chunk_tokens.call_args.kwargs
                    self.assertEqual(kwargs["small_tokens"], 4096)
                    self.assertEqual(
                        kwargs["floor_tokens"],
                        envs.SGLANG_PREFILL_SHARE_FLOOR_TOKENS.get(),
                    )
                    self.assertEqual(
                        built.exception.args[0], ["chunk", "small1", "small2"]
                    )
                    self.assertEqual(list(s.waiting_queue), [big])
                else:
                    s.schedule_planner.share_chunk_tokens.assert_not_called()
                    s.schedule_planner.next_chunk_tokens.assert_called_once()
                    # Stock scan: queue order, nothing passed over.
                    self.assertEqual(built.exception.args[0][:2], ["chunk", "big"])

    def _small_first_scheduler(self, chunk, waiting, adder_class):
        s = self._scheduler(
            running=[], final_chunk=chunk, waiting=waiting, adder_class=adder_class
        )
        s._small_first_refused = set()
        s._small_first_refused_owner = None
        s._small_first_cap_hold = 0
        return s

    def _build(self, s, **envs_):
        from contextlib import ExitStack

        from sglang.srt.environ import envs

        def capture(can_run_list, *_args, **_kwargs):
            raise _BatchBuilt([r.rid for r in can_run_list])

        with ExitStack() as stack:
            for name, value in envs_.items():
                stack.enter_context(getattr(envs, name).override(value))
            stack.enter_context(
                get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS)
            )
            stack.enter_context(
                patch.object(ScheduleBatch, "init_new", side_effect=capture)
            )
            stack.enter_context(patch("sglang.srt.managers.scheduler.set_time_batch"))
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )
        return built.exception.args[0]

    def test_small_first_caps_the_shared_chunk_and_sets_the_hold(self):
        """SGLANG_PREFILL_SMALL_FIRST_CAP_TOKENS: a resumed chunk sharing its pass
        with small requests takes at most the cap; the pass sets the cap's hold."""
        seen = {}

        class _CapAdder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = 16384

            def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
                seen["chunk_tokens"] = chunk_tokens
                self._admit(req)
                self.rem_chunk_tokens -= chunk_tokens
                return req  # unfinished

        for cap in (0, 4096):
            with self.subTest(cap=cap):
                chunk = _Req(holds_row=True, rid="chunk", input_len=64)
                small = _Req(holds_row=False, rid="small", input_len=4)
                s = self._small_first_scheduler(chunk, [small], _CapAdder)
                s.schedule_planner.share_chunk_tokens.return_value = (
                    14336,
                    lambda req, rem: rem >= 4,
                )
                s.schedule_planner.cap_chunk_tokens = lambda t, c, p: min(t, c)
                rids = self._build(
                    s,
                    SGLANG_PREFILL_SMALL_FIRST_TOKENS=8192,
                    SGLANG_PREFILL_SMALL_FIRST_CAP_TOKENS=cap,
                    SGLANG_PREFILL_SMALL_FIRST_CAP_HOLD_PASSES=2,
                )
                self.assertEqual(rids, ["chunk", "small"])
                self.assertEqual(seen["chunk_tokens"], 4096 if cap else 14336)
                kwargs = s.schedule_planner.share_chunk_tokens.call_args.kwargs
                self.assertEqual(kwargs["small_tokens"], 8192)
                self.assertEqual(kwargs["excluded"], set())
                self.assertEqual(s._small_first_cap_hold, 2)

    def test_small_first_overcommit_admits_small_requests_without_the_rest(self):
        """SGLANG_PREFILL_SMALL_FIRST_OVERCOMMIT: a small request is priced inside
        `without_chunk_rest`; without it memory refuses it and the scheduler
        remembers the refusal for the rest of this chunked request."""
        from contextlib import contextmanager

        class _Budget:
            has_state_slots = False
            lifted = False

            @contextmanager
            def without_chunk_rest(self):
                self.lifted = True
                try:
                    yield
                finally:
                    self.lifted = False

        class _MemAdder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.memory_budget = _Budget()
                self.rem_chunk_tokens = 16384

            def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
                self._admit(req)
                self.rem_chunk_tokens -= chunk_tokens
                return req  # unfinished: its rest is committed

            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                if not self.memory_budget.lifted:
                    return PrefillOutcome(
                        admitted=False, scan_verdict=AddReqResult.NO_TOKEN
                    )
                self._admit(req)
                return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)

            def batch_is_full_after_no_token(self, req):
                return False

        for overcommit in (False, True):
            with self.subTest(overcommit=overcommit):
                chunk = _Req(holds_row=True, rid="chunk", input_len=64)
                small = _Req(holds_row=False, rid="small", input_len=4)
                s = self._small_first_scheduler(chunk, [small], _MemAdder)
                s.schedule_planner.share_chunk_tokens.return_value = (
                    8192,
                    lambda req, rem: True,
                )
                rids = self._build(
                    s,
                    SGLANG_PREFILL_SMALL_FIRST_TOKENS=8192,
                    SGLANG_PREFILL_SMALL_FIRST_OVERCOMMIT=overcommit,
                )
                if overcommit:
                    self.assertEqual(rids, ["chunk", "small"])
                    self.assertEqual(s._small_first_refused, set())
                else:
                    self.assertEqual(rids, ["chunk"])
                    self.assertEqual(s._small_first_refused, {"small"})
                    self.assertEqual(s._small_first_refused_owner, "chunk")

    def test_small_first_passes_over_a_refused_small_request(self):
        """SGLANG_PREFILL_SMALL_FIRST_PASS_REFUSED: a small request admission
        refuses (its own load-back does not fit) no longer ends the scan; the
        small requests behind it are still tried."""

        def adder_refusing(verdict):
            class _RefuseAdder(_Adder):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.rem_chunk_tokens = 16384

                def add_chunked_req(
                    self, req, chunk_tokens, truncation_align_size=None
                ):
                    self._admit(req)
                    self.rem_chunk_tokens -= chunk_tokens
                    return req

                def add_one_req(self, req, has_chunked_req, truncation_align_size):
                    if req.rid == "head":
                        return PrefillOutcome(admitted=False, scan_verdict=verdict)
                    self._admit(req)
                    return PrefillOutcome(
                        admitted=True, scan_verdict=AddReqResult.CONTINUE
                    )

                def batch_is_full_after_no_token(self, req):
                    return True

            return _RefuseAdder

        for verdict in (AddReqResult.NO_TOKEN, AddReqResult.OTHER):
            for pass_refused in (False, True):
                with self.subTest(verdict=verdict.name, pass_refused=pass_refused):
                    chunk = _Req(holds_row=True, rid="chunk", input_len=64)
                    head = _Req(holds_row=False, rid="head", input_len=4)
                    after = _Req(holds_row=False, rid="after", input_len=4)
                    s = self._small_first_scheduler(
                        chunk, [head, after], adder_refusing(verdict)
                    )
                    s.schedule_planner.share_chunk_tokens.return_value = (
                        8192,
                        lambda req, rem: True,
                    )
                    rids = self._build(
                        s,
                        SGLANG_PREFILL_SMALL_FIRST_TOKENS=8192,
                        SGLANG_PREFILL_SMALL_FIRST_PASS_REFUSED=pass_refused,
                    )
                    self.assertEqual(
                        rids, ["chunk", "after"] if pass_refused else ["chunk"]
                    )
                    self.assertEqual(s._small_first_refused, {"head"})

    def test_small_first_caps_a_large_request_starting_in_a_small_pass(self):
        """A large request starting its chunk in a pass that carries a small one
        takes at most the cap, and its chunk closes the pass."""
        seen = {}

        class _StartAdder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = 16384

            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                self._admit(req)
                if req.rid == "big":
                    seen["limit"] = self.rem_chunk_tokens
                    self.new_chunked_req = req
                    self.rem_chunk_tokens = 0  # the chunk takes its whole limit
                else:
                    self.rem_chunk_tokens -= len(req.origin_input_ids)
                return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)

        # The final chunk finishes in this pass, so a new chunk may start.
        chunk = _Req(holds_row=True, rid="chunk", input_len=64)
        small = _Req(holds_row=False, rid="small", input_len=4)
        big = _Req(holds_row=False, rid="big", input_len=50000)
        after = _Req(holds_row=False, rid="after", input_len=4)
        s = self._small_first_scheduler(chunk, [small, big, after], _StartAdder)
        s.schedule_planner.share_chunk_tokens.return_value = (
            64,
            lambda req, rem: True,
        )
        s.schedule_planner.cap_chunk_tokens = lambda t, c, p: min(t, c)
        rids = self._build(
            s,
            SGLANG_PREFILL_SMALL_FIRST_TOKENS=8192,
            SGLANG_PREFILL_SMALL_FIRST_CAP_TOKENS=4096,
        )
        self.assertEqual(rids, ["chunk", "small", "big"])
        self.assertEqual(seen["limit"], 4096)
        self.assertEqual(list(s.waiting_queue), [after])


if __name__ == "__main__":
    unittest.main()
