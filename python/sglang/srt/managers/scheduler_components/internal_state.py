"""Readback and runtime updates for the scheduler's internal state.

Holds the live ``Scheduler`` because both sides answer about the state at call
time; it only reads it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from sglang.srt.environ import envs, exportable_env_vars
from sglang.srt.managers.io_struct import (
    GetInternalStateReq,
    GetInternalStateReqOutput,
    SetInternalStateReq,
    SetInternalStateReqOutput,
)
from sglang.srt.managers.scheduler_components.memory_usage import build_memory_usage
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_lora,
    get_parallel,
    get_spec,
)
from sglang.srt.server_args import compute_world_size, redact_server_args_secrets
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# The CUDA graph phases whose captured memory a PD router attributes to decode.
_DECODE_GRAPH_PHASES = ("decode", "target_verify", "draft_decode", "draft_extend")


# Keys that change the admission cap: they resize the min-free-slots default
# and reopen a batch marked full under the old cap.
_ADMISSION_CAP_KEYS = frozenset({"pp_max_micro_batch_size", "max_running_requests_cap"})


class UpdateRejected(Exception):
    """A requested update is not applicable to this scheduler."""


class SchedulerInternalStateController:
    def __init__(self, scheduler: Scheduler, record_step_time: bool) -> None:
        self.scheduler = scheduler
        self.record_step_time = record_step_time

    # ---------------------------------------------------------------- readback

    def get_internal_state(self, recv_req: GetInternalStateReq):
        # Resolved config (pristine server_args + post-publish overrides) so a
        # readback reflects values changed via /set_internal_state, not startup.
        # Every reader reports it (`internal_states` in `/server_info` and
        # `Engine.get_server_info`), so the credentials stay out.
        state = redact_server_args_secrets(get_context().resolved_server_args_dict())
        for contribute in (
            self._add_topology,
            self._add_memory_usage,
            self._add_disaggregation,
            self._add_elastic_ep,
            self._add_speculative,
            self._add_lora,
            self._add_step_times,
            self._add_rust_server,
            self._add_env_vars,
            self._add_chain_topp,
            self._add_pfk5_glue,
            self._add_pfk8_ag,
            self._add_session_demote,
            self._add_decode_admit_cap,
            self._add_ec1_hix,
        ):
            contribute(state)
        # A bound signal handler is not msgpack-serializable, and no reader
        # consumes it.
        state.pop("custom_sigquit_handler", None)
        return GetInternalStateReqOutput(internal_state=msgspec_to_builtins(state))

    def _add_decode_admit_cap(self, state: Dict[str, Any]) -> None:
        # b2cap-1: PD decode admission cap counters (only while the object exists).
        cap = getattr(self.scheduler, "disagg_decode_admit_cap", None)
        if cap is not None:
            state["decode_admit_cap"] = cap.summary()

    def _add_ec1_hix(self, state: Dict[str, Any]) -> None:
        from sglang.srt.disaggregation import prefill as _prefill

        state["ec1_hix"] = _prefill.ec1_hix_summary()

    def _add_session_demote(self, state: Dict[str, Any]) -> None:
        demoter = getattr(self.scheduler.tree_cache, "session_demoter", None)
        if demoter is not None:
            state["session_demote"] = demoter.summary()

    def _add_pfk5_glue(self, state: Dict[str, Any]) -> None:
        from sglang.kernels.ops.gemm import pfk5_glue

        state["pfk5_glue"] = {
            "value": pfk5_glue.glue_value(),
            "mask": pfk5_glue.glue_mask(),
            "sm_margin": pfk5_glue.sm_margin(),
            "calls": dict(pfk5_glue.CALLS),
        }

    def _add_pfk8_ag(self, state: Dict[str, Any]) -> None:
        from sglang.srt.layers.cp import cp_mnnvl_comm

        blocks, unroll = cp_mnnvl_comm.push_ag_config()
        state["pfk8_ag"] = {
            "enabled": int(cp_mnnvl_comm.push_ag_enabled()),
            "blocks": blocks,
            "unroll": unroll,
            "calls": dict(cp_mnnvl_comm.PUSH_CALLS),
        }

    def _add_topology(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        state["world_size"] = compute_world_size(
            dp_size=get_parallel().dp_size,
            tp_size=get_parallel().tp_size,
            pp_size=get_parallel().pp_size,
        )
        state["startup_time"] = scheduler.startup_time
        state["effective_max_running_requests_per_dp"] = scheduler.max_running_requests
        state["last_gen_throughput"] = scheduler.metrics_reporter.last_gen_throughput

    def _add_memory_usage(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        draft_worker = scheduler.draft_worker
        state["memory_usage"] = build_memory_usage(
            weight_gb=scheduler.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_gb=scheduler.token_to_kv_pool_allocator.get_kvcache().mem_usage,
            startup_available_gb=scheduler.startup_available_gpu_memory_gb,
            token_capacity=scheduler.max_total_num_tokens,
            token_capacity_swa=scheduler.swa_tokens_per_layer,
            token_capacity_window=scheduler.window_token_capacities(),
            target_graph_memory_usage=scheduler.tp_worker.graph_memory_usage,
            draft_graph_memory_usage=(
                None if draft_worker is None else draft_worker.graph_memory_usage
            ),
        )

    def _add_disaggregation(self, state: Dict[str, Any]) -> None:
        # PD role switch: report this instance's role and the decode CUDA graph
        # batch sizes it captured, which a router feeds back as
        # PdRoleSwitchReqInput.decode_cuda_graph_bs.
        mode = self.scheduler.disaggregation_mode
        graph_memory = state["memory_usage"]["graph"]
        state["disaggregation_mode"] = mode.value
        # Last chunks this PP prefill stage sent at forward end
        # (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND).
        early_send = self.scheduler.disagg_prefill_early_send_stats
        if early_send is not None:
            state["pp_pd_prefill_early_sends"] = early_send["early"]
        state["decode_cuda_graph_bs"] = (
            self.scheduler.tp_worker.get_decode_cuda_graph_bs()
        )
        state["decode_cuda_graph_memory_gb"] = round(
            sum(graph_memory[phase] for phase in _DECODE_GRAPH_PHASES), 3
        )
        prealloc_queue = self.scheduler.disagg_decode_prealloc_queue
        if prealloc_queue is not None:
            state["decode_prefix_reuse"] = {
                "published": prealloc_queue.published_destinations,
                "prefix": prealloc_queue.prefix_destinations,
                "prefix_tokens": prealloc_queue.prefix_destination_tokens,
            }

    def _add_elastic_ep(self, state: Dict[str, Any]) -> None:
        if get_exec().moe.elastic_ep_backend is None:
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        state["is_scaling_elastic_ep"] = ElasticEPStateManager.is_scaling()
        state["effective_ep_size"] = ElasticEPStateManager.get_effective_ep_size()
        state["pending_ep_size"] = ElasticEPStateManager.get_pending_ep_size()
        state["scale_phase"] = ElasticEPStateManager.get_scale_phase()
        state["elastic_ep_last_error"] = ElasticEPStateManager.get_last_error()

    def _add_speculative(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        if scheduler.spec_algorithm.is_none():
            return
        accept_length = self._average_accept_length()
        if accept_length is not None:
            state["avg_spec_accept_length"] = accept_length
        if (
            scheduler.spec_algorithm.is_dflash_family()
            and scheduler.draft_worker is not None
        ):
            info_record = scheduler.draft_worker.dump_info_records()
            if info_record is not None:
                state["dspark_info_record"] = info_record
            if scheduler.spec_algorithm.is_dflash():
                self._add_dflash_sparse_verify(state)

    def _add_dflash_sparse_verify(self, state: Dict[str, Any]) -> None:
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        draft_worker = self.scheduler.draft_worker
        if isinstance(draft_worker, DFlashWorkerV2):
            sparse_verify_ct = draft_worker.sparse_verify_ct
            if sparse_verify_ct is not None:
                state["dflash_sparse_verify_ct"] = sparse_verify_ct

    def _add_lora(self, state: Dict[str, Any]) -> None:
        if not get_lora().enable_lora:
            return
        lora_manager = self.scheduler.tp_worker.model_runner.lora_manager
        state["loaded_lora_ids"] = {
            lora_ref.lora_name: lora_id
            for lora_id, lora_ref in lora_manager.lora_refs.items()
        }

    def _add_step_times(self, state: Dict[str, Any]) -> None:
        if self.record_step_time:
            state["step_time_dict"] = self.scheduler.metrics_reporter.step_time_dict

    def _add_rust_server(self, state: Dict[str, Any]) -> None:
        if self.scheduler.rust_server is not None:
            state["rust_mm_transport"] = self.scheduler.rust_server.mm_transport_stats()
            state["rust_server_startup_time"] = self.scheduler.rust_server.startup_time

    def _add_env_vars(self, state: Dict[str, Any]) -> None:
        if envs.SGLANG_EXPOSE_OWN_ENV_VARS.get():
            state["env_vars"] = exportable_env_vars()

    def _add_chain_topp(self, state: Dict[str, Any]) -> None:
        # Reads the device counters (host sync), per query only.
        import torch

        if not (
            get_spec().speculative_use_chain_top_p_sampling
            and torch.cuda.is_available()
        ):
            return
        from sglang.srt.speculative.chain_topp_sampling import chain_topp_record

        record = chain_topp_record(torch.device("cuda", torch.cuda.current_device()))
        if record is not None:
            state["chain_topp_sampling"] = record

    # ------------------------------------------------------------------ update

    def set_internal_state(self, recv_req: SetInternalStateReq):
        handlers = self._update_handlers()
        requested = recv_req.server_args
        try:
            for key, value in requested.items():
                handler = handlers.get(key)
                if handler is None:
                    raise UpdateRejected(f"Updating {key} is not supported.")
                # A validator that does not expect None would raise on it and
                # take down the scheduler loop.
                if value is None and not handler.accepts_none:
                    raise UpdateRejected(f"Updating {key} to null is not supported.")
                handler.validate(key, value)
        except UpdateRejected as rejection:
            logger.warning(str(rejection))
            return SetInternalStateReqOutput(updated=False)

        self._clear_hicache_consumer()
        # Worker commands apply directly; config keys land in one override.
        overrides = {}
        for key, value in requested.items():
            overrides.update(handlers[key].apply(key, value) or {})
        if overrides:
            get_context().override(source="update_server_args", **overrides)
            logger.info(f"Config updated via context override: {overrides}")
            if overrides.keys() & _ADMISSION_CAP_KEYS:
                self.scheduler.init_min_free_slots_delayer()
                # A batch marked full under the old cap would stay closed until
                # a running request leaves, even if the cap went up.
                self.scheduler.running_batch.batch_is_full = False
        return SetInternalStateReqOutput(updated=True)

    def _clear_hicache_consumer(self) -> None:
        """Drop the HiCache layer-load consumer left by the last batch.

        Several switches recapture CUDA graphs. A capture forward reads the KV
        pool, whose get_*_buffer waits on the consumer's per-layer load events;
        after a host-cache load-back those events sit on the uncaptured load
        stream, so the capture fails with cudaErrorStreamCaptureIsolation. The
        worker sets the consumer again before every batch forward
        (TpModelWorker.forward_batch_generation), and the batch that owned it was
        launched already, so clearing it only affects forwards run inside this
        request (the captures, which load nothing).
        """
        worker = getattr(self.scheduler, "tp_worker", None)
        counter = getattr(worker, "hicache_layer_transfer_counter", None)
        if counter is not None:
            counter.set_consumer(-1)

    def _update_handlers(self) -> Dict[str, _UpdateHandler]:
        return {
            "pp_max_micro_batch_size": _UpdateHandler(
                self._validate_pp_micro_batch_size, _override
            ),
            "max_running_requests_cap": _UpdateHandler(
                self._validate_max_running_requests_cap, _override, accepts_none=True
            ),
            "speculative_accept_threshold_single": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "speculative_accept_threshold_acc": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "dspark_force_budget_frac": _UpdateHandler(
                self._validate_dspark_budget_frac,
                self._apply_dspark_budget_frac,
                accepts_none=True,
            ),
            "dspark_clear_info_records": _UpdateHandler(
                self._validate_dspark_clear_records, self._apply_dspark_clear_records
            ),
            "mtpk2_draft_tail": _UpdateHandler(
                self._validate_mtpk2_draft_tail, self._apply_mtpk2_draft_tail
            ),
            "mtpk2_air_fused": _UpdateHandler(
                self._validate_mtpk2_air_fused, self._apply_mtpk2_air_fused
            ),
            "simulate_acc_len": _UpdateHandler(
                self._validate_simulate_acc_len, self._apply_simulate_acc_len
            ),
            "glm54_mega": _UpdateHandler(
                self._validate_glm54_mega, self._apply_glm54_mega
            ),
            "mk2_k2b": _UpdateHandler(self._validate_mk2_k2b, self._apply_mk2_k2b),
            "tpmk_front": _UpdateHandler(
                self._validate_tpmk_front, self._apply_tpmk_front
            ),
            "plmk2_back": _UpdateHandler(
                self._validate_plmk2_back, self._apply_plmk2_back
            ),
            "moek_c1": _UpdateHandler(self._validate_moek_c1, self._apply_moek_c1),
            "moek2_t1": _UpdateHandler(self._validate_moek_c1, self._apply_moek2_t1),
            "depmk_back": _UpdateHandler(
                self._validate_depmk_back, self._apply_depmk_back
            ),
            "pfk5_glue": _UpdateHandler(
                self._validate_pfk5_glue, self._apply_pfk5_glue
            ),
            "pfk8_ag": _UpdateHandler(self._validate_pfk8_ag, self._apply_pfk8_ag),
            "moek3_cm": _UpdateHandler(self._validate_moek3_cm, self._apply_moek3_cm),
            "absorb_under_indexer": _UpdateHandler(
                self._validate_absorb_under_indexer, self._apply_absorb_under_indexer
            ),
            # engine-4 (v7.6k) runtime keys for boot-time envs, so A/Bs stop restarting servers.
            "moemk_pair_route": _UpdateHandler(
                self._validate_recapture_flag, self._apply_moemk_pair_route
            ),
            "l3cmb1_padpush": _UpdateHandler(
                self._validate_recapture_flag, self._apply_l3cmb1_padpush
            ),
            "l3cmb1_attn": _UpdateHandler(
                self._validate_l3cmb1_attn, self._apply_l3cmb1_attn
            ),
            "push_ar_early_tail": _UpdateHandler(
                self._validate_recapture_flag, self._apply_push_ar_early_tail
            ),
            "k2b_aux_split": _UpdateHandler(
                self._validate_recapture_flag, self._apply_k2b_aux_split
            ),
            # egranr-1 RSflag: push AR trigger point (bit mask 0..15: 1/2 late, 4/8 early), recaptures.
            "push_ar_late_trigger": _UpdateHandler(
                self._validate_push_ar_late_trigger, self._apply_push_ar_late_trigger
            ),
            "hicache_storage_hit_loss_requeries": _UpdateHandler(
                self._validate_hit_loss_requeries, self._apply_hit_loss_requeries
            ),
            "hicache_exclusive_l3_forget_on_reload": _UpdateHandler(
                self._validate_forget_on_reload, self._apply_forget_on_reload
            ),
            "prefill_share_small_tokens": _UpdateHandler(
                self._validate_prefill_share, self._apply_prefill_share
            ),
            "prefill_share_floor_tokens": _UpdateHandler(
                self._validate_prefill_share, self._apply_prefill_share
            ),
            **{
                key: _UpdateHandler(
                    self._validate_prefill_share, self._apply_prefill_share
                )
                for key in (
                    "prefill_small_first_tokens",
                    "prefill_small_first_guard_tokens",
                    "prefill_small_first_cap_tokens",
                    "prefill_small_first_cap_hold_passes",
                    "prefill_small_first_overcommit",
                    "prefill_small_first_pass_refused",
                )
            },
            "dftd": _UpdateHandler(self._validate_dftd, self._apply_dftd),
            "h64fb": _UpdateHandler(self._validate_h64fb, self._apply_h64fb),
            "dftd_eplb_stat": _UpdateHandler(
                self._validate_dftd_eplb_stat, self._apply_dftd_eplb_stat
            ),
            "dftd_eplb_place": _UpdateHandler(
                self._validate_dftd_eplb_place, self._apply_dftd_eplb_place
            ),
            "eplb_nb_place": _UpdateHandler(
                self._validate_eplb_nb_place, self._apply_eplb_nb_place
            ),
            "dg_mega_moe_wide_tile": _UpdateHandler(
                self._validate_dg_mega_moe_wide_tile,
                self._apply_dg_mega_moe_wide_tile,
            ),
            "session_demote": _UpdateHandler(
                self._validate_session_demote, self._apply_session_demote
            ),
            # b2cap-1: PD decode admission cap (--disaggregation-decode-admission-cap /
            # -max-wait-ms / SGLANG_DECODE_ADMIT_GUARD_EVERY) at runtime; host-side only.
            "decode_admit_cap": _UpdateHandler(
                self._validate_decode_admit, self._apply_decode_admit
            ),
            "decode_admit_max_wait_ms": _UpdateHandler(
                self._validate_decode_admit, self._apply_decode_admit
            ),
            "decode_admit_guard_every": _UpdateHandler(
                self._validate_decode_admit, self._apply_decode_admit
            ),
            "ec1_hix": _UpdateHandler(self._validate_ec1_hix, self._apply_ec1_hix),
        }

    def _validate_decode_admit(self, key: str, value: Any) -> None:
        """b2cap-1 runtime switches for the PD decode admission cap (admit_cap.py):
        decode_admit_cap: integer in [0, max_running_requests] (0 = off);
        decode_admit_max_wait_ms: number >= 0, or -1 for no guard;
        decode_admit_guard_every: integer in [1, 100000].
        Only on a PD decode server, without PP or decode host receive (as the boot
        flag), with control requests broadcast over the TP group so every rank
        applies the change at the same scheduler iteration. Allowed while requests
        run: the switch only changes which waiting requests the next batch
        selection admits, the same on every rank; no graph or kernel changes."""
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.runtime_context import get_disagg, is_control_broadcast_local

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UpdateRejected(f"{key} must be a number, got {value!r}.")
        if key == "decode_admit_cap":
            upper = self.scheduler.max_running_requests
            if value != int(value) or not 0 <= value <= upper:
                raise UpdateRejected(
                    f"{key} must be an integer in [0, {upper}], got {value!r}."
                )
        elif key == "decode_admit_max_wait_ms":
            if value != -1 and value < 0:
                raise UpdateRejected(
                    f"{key} must be >= 0 ms, or -1 for no guard, got {value!r}."
                )
        elif value != int(value) or not 1 <= value <= 100000:
            raise UpdateRejected(
                f"{key} must be an integer in [1, 100000], got {value!r}."
            )
        if self.scheduler.disaggregation_mode != DisaggregationMode.DECODE:
            raise UpdateRejected(f"{key} needs a PD decode server.")
        if get_parallel().pp_size > 1:
            raise UpdateRejected(f"{key} does not support pipeline parallelism.")
        if get_disagg().disaggregation_decode_host_receive_threshold < 1:
            raise UpdateRejected(f"{key} does not support decode host receive.")
        if is_control_broadcast_local():
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )

    def _apply_decode_admit(self, key: str, value: Any) -> None:
        import math

        from sglang.srt.disaggregation.admit_cap import maybe_create_decode_admit_cap
        from sglang.srt.runtime_context import get_disagg

        scheduler = self.scheduler
        cap = scheduler.disagg_decode_admit_cap
        if cap is None:
            # Off at boot: build a live object (k = 0 keeps it off) with the boot
            # max wait; sync groups as the boot path (scheduler.py).
            cap = maybe_create_decode_admit_cap(
                k=0,
                max_wait_ms=get_disagg().disaggregation_decode_admission_max_wait_ms,
                sync_groups=[scheduler.attn_tp_cpu_group, scheduler.attn_cp_cpu_group],
                log_stats=get_parallel().tp_rank == 0,
                force=True,
            )
            scheduler.disagg_decode_admit_cap = cap
        before = cap.summary()
        if key == "decode_admit_cap":
            cap.set_k(int(value))
        elif key == "decode_admit_max_wait_ms":
            cap.set_max_wait_s(math.inf if value == -1 else float(value) / 1e3)
        else:
            cap.set_guard_every(int(value))
        after = cap.summary()
        logger.info(
            f"{key}: k {before['k']} -> {after['k']}, max_wait_ms "
            f"{before['max_wait_ms']} -> {after['max_wait_ms']}, guard_every "
            f"{before['guard_every']} -> {after['guard_every']}"
        )

    def _validate_ec1_hix(self, key: str, value: Any) -> None:
        """Measurement switch for same-server A/Bs of engine-c1 hix
        (SGLANG_EC1_CP_HOST_INDICES): 0 = stock blocking index copies, 1 = host-index
        sends. Only on a fully idle scheduler, so no send or queued prefetch spans
        the switch."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be 0 or 1, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_ec1_hix(self, key: str, value: Any) -> None:
        from sglang.srt.disaggregation import prefill as _prefill

        before = _prefill.ec1_hix_set_runtime(value)
        logger.info(f"{key}: {before} -> {value}")
        return None

    def _validate_session_demote(self, key: str, value: Any) -> None:
        """Measurement switch for same-server A/Bs of session demotion: sets the
        live mask to 0 (plain recency) or a subset of the SGLANG_SESSION_DEMOTE
        startup mask. Only on a fully idle scheduler, so every rank's tree
        replica switches between the same two requests; the switch resets the
        demoter's session state and counters (flush the cache with it)."""
        demoter = getattr(self.scheduler.tree_cache, "session_demoter", None)
        if demoter is None:
            raise UpdateRejected(
                f"{key} needs a server started with SGLANG_SESSION_DEMOTE != 0."
            )
        if isinstance(value, bool) or not isinstance(value, int):
            raise UpdateRejected(f"{key} must be an integer, got {value!r}.")
        if value & ~demoter.startup_mask:
            raise UpdateRejected(
                f"{key}={value} is not a subset of the startup mask "
                f"{demoter.startup_mask}."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_session_demote(self, key: str, value: Any) -> None:
        demoter = self.scheduler.tree_cache.session_demoter
        before = demoter.mask
        demoter.set_mask(value)
        logger.info(f"{key}: {before} -> {value}")
        return None

    _PREFILL_SHARE_ENVS = {
        "prefill_share_small_tokens": "SGLANG_PREFILL_SHARE_SMALL_TOKENS",
        "prefill_share_floor_tokens": "SGLANG_PREFILL_SHARE_FLOOR_TOKENS",
        "prefill_small_first_tokens": "SGLANG_PREFILL_SMALL_FIRST_TOKENS",
        "prefill_small_first_guard_tokens": "SGLANG_PREFILL_SMALL_FIRST_GUARD_TOKENS",
        "prefill_small_first_cap_tokens": "SGLANG_PREFILL_SMALL_FIRST_CAP_TOKENS",
        "prefill_small_first_cap_hold_passes": (
            "SGLANG_PREFILL_SMALL_FIRST_CAP_HOLD_PASSES"
        ),
        "prefill_small_first_overcommit": "SGLANG_PREFILL_SMALL_FIRST_OVERCOMMIT",
        "prefill_small_first_pass_refused": "SGLANG_PREFILL_SMALL_FIRST_PASS_REFUSED",
    }

    def _validate_prefill_share(self, key: str, value: Any) -> None:
        """Measurement switch for same-server A/Bs of size-class prefill chunk sharing
        and small-first prefill: sets SGLANG_PREFILL_SHARE_SMALL_TOKENS (0: off),
        SGLANG_PREFILL_SHARE_FLOOR_TOKENS or a SGLANG_PREFILL_SMALL_FIRST_* knob
        (overcommit: 0 / 1). Only on a fully idle scheduler, so every rank of the
        attention group switches between the same two passes."""
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise UpdateRejected(f"{key} must be an integer >= 0, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_prefill_share(self, key: str, value: Any) -> None:
        field = getattr(envs, self._PREFILL_SHARE_ENVS[key])
        before = field.get()
        if isinstance(before, bool):
            value = bool(value)
        field.set(value)
        logger.info(f"{key}: {before} -> {value}")
        return None

    def _validate_pp_micro_batch_size(self, key: str, value: Any) -> None:
        upper = self.scheduler.max_running_requests // get_parallel().pp_size
        if value < 1 or value > upper:
            raise UpdateRejected(
                f"Updating {key} to {value} is rejected because it is out of "
                f"the valid range [1, {upper}]."
            )

    def _validate_max_running_requests_cap(self, key: str, value: Any) -> None:
        # None lifts the cap. The cap is global, like --max-running-requests,
        # and a rank share above max_running_requests would need memory that
        # startup did not reserve.
        if value is None:
            return
        if get_parallel().pp_size > 1:
            raise UpdateRejected(
                f"Updating {key} is rejected under pipeline parallelism; "
                "update pp_max_micro_batch_size instead."
            )
        attn_dp_size = get_parallel().attn_dp_size
        upper = (self.scheduler.max_running_requests + 1) * attn_dp_size - 1
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not (1 <= value <= upper)
        ):
            raise UpdateRejected(
                f"Updating {key} to {value} is rejected because it is out of "
                f"the valid range [1, {upper}]."
            )

    def _validate_accept_threshold(self, key: str, value: Any) -> None:
        from sglang.srt.sampling.watermarking.runtime import (
            watermark_requires_exact_acceptance,
        )

        # A relaxed threshold stops acceptance from sampling exactly from the
        # target policy, which is what a captured sampling mask describes.
        algorithm = self.scheduler.spec_algorithm
        if float(value) == 1.0:
            return
        if watermark_requires_exact_acceptance(algorithm):
            raise UpdateRejected(
                f"Updating {key} is rejected because {algorithm.name} watermarking requires "
                "acceptance thresholds of 1."
            )
        if algorithm.is_dflash() and self._has_active_sampling_mask_request():
            raise UpdateRejected(
                f"Updating {key} is rejected while DFlash sampling-mask "
                "requests are active."
            )

    def _apply_accept_threshold(self, key: str, value: Any) -> Dict[str, Any]:
        # Acceptance statistics describe the previous threshold; start over.
        accept_length = self._average_accept_length()
        if accept_length is not None:
            logger.info(f"avg_spec_accept_length={accept_length}")
        metrics_reporter = self.scheduler.metrics_reporter
        metrics_reporter.spec_total_num_accept_tokens = (
            metrics_reporter.spec_total_num_forward_ct
        ) = 0
        return {key: value}

    def _validate_simulate_acc_len(self, key: str, value: Any) -> None:
        """Measurement switch between forced (synthetic) acceptance at a given
        mean length and real verification, without a restart. EAGLE-family
        workers only: they read the forced length at every verify (eager and
        post-verify graphs, which key their captures on it); DFlash-family
        workers fix it at import. Only on a fully idle scheduler, so no request
        straddles the flip and the prefix-cache flush that goes with it succeeds."""
        from sglang.srt.speculative import spec_utils

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UpdateRejected(f"{key} must be a number (<= 0 turns it off).")
        algorithm = self.scheduler.spec_algorithm
        if not algorithm.is_eagle():
            raise UpdateRejected(
                f"Updating {key} needs an EAGLE-family speculative worker, got "
                f"{algorithm.name}."
            )
        if float(value) > 0:
            # Method and token mode stay the ones the server started with.
            token_mode = spec_utils.SIMULATE_ACC_TOKEN_MODE
            if token_mode not in ("fixed", "real-draft-token"):
                raise UpdateRejected(
                    f"{key}: SGLANG_SIMULATE_ACC_TOKEN_MODE={token_mode!r} is not "
                    "'fixed' or 'real-draft-token'."
                )
            if (
                token_mode == "real-draft-token"
                and get_spec().speculative_eagle_topk != 1
            ):
                raise UpdateRejected(
                    f"{key} with real draft tokens needs speculative_eagle_topk=1."
                )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_simulate_acc_len(self, key: str, value: Any) -> None:
        from sglang.srt.speculative import spec_utils

        before = spec_utils.SIMULATE_ACC_LEN
        accept_length = self._average_accept_length()
        new = float(value) if float(value) > 0 else -1.0
        # Readers through envs (sampling-mask checks, DSpark validation) and the
        # verify path (spec_utils, read at every call) flip together.
        envs.SGLANG_SIMULATE_ACC_LEN.set(new)
        spec_utils.SIMULATE_ACC_LEN = new
        # Cached prefixes were computed under the previous acceptance mode; a
        # flush also zeroes the acceptance counters, so the next readback
        # describes the new mode only.
        if not self.scheduler.flush_cache():
            logger.warning(f"{key}: the cache flush after the switch did not run")
        metrics_reporter = self.scheduler.metrics_reporter
        metrics_reporter.spec_total_num_accept_tokens = (
            metrics_reporter.spec_total_num_forward_ct
        ) = 0
        logger.info(
            f"{key}: {before} -> {new} (method={spec_utils.SIMULATE_ACC_METHOD}, "
            f"token_mode={spec_utils.SIMULATE_ACC_TOKEN_MODE}); "
            f"avg_spec_accept_length before the switch: {accept_length}"
        )
        return None

    @staticmethod
    def _parse_glm54_mega(value: Any):
        # SetInternalStateReq carries numbers only: the code is FRONT * 10 + BACK.
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        if value not in (0, 1, 2, 10, 11, 12):
            return None
        return value // 10, value % 10

    def _validate_glm54_mega(self, key: str, value: Any) -> None:
        """Measurement switch for paired same-server A/Bs of sgl-nvidia-mega's GLM-5.4
        units: the integer code FRONT * 10 + BACK (0, 1, 2, 10, 11 or 12) sets
        SGLANG_GLM54_MEGA_FRONT (0/1) and SGLANG_GLM54_MEGA_BACK (0/1/2), then recaptures
        the target's decode / verify CUDA graphs, where the bindings decide. Only on a
        fully idle scheduler."""
        if self._parse_glm54_mega(value) is None:
            raise UpdateRejected(
                f"{key} must be the integer FRONT * 10 + BACK with FRONT in 0/1 and "
                f"BACK in 0/1/2 (0, 1, 2, 10, 11, 12), got {value!r}."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_glm54_mega(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.kernel_plugins.nvidia import (
            glm_loop_back_binding,
            glm_loop_front_binding,
        )

        front, back = self._parse_glm54_mega(value)
        before = (
            envs.SGLANG_GLM54_MEGA_FRONT.get(),
            envs.SGLANG_GLM54_MEGA_BACK.get(),
        )
        envs.SGLANG_GLM54_MEGA_FRONT.set(front)
        envs.SGLANG_GLM54_MEGA_BACK.set(back)
        self.scheduler.wait_for_launched_forward()
        glm_loop_front_binding.engaged_calls = 0
        glm_loop_back_binding.engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: front,back {before} -> {(front, back)}; target decode/verify graphs "
            f"recaptured in {time.perf_counter() - t0:.1f} s; engaged calls while "
            f"capturing: front {glm_loop_front_binding.engaged_calls}, back "
            f"{glm_loop_back_binding.engaged_calls}"
        )
        return None

    def _validate_mk2_k2b(self, key: str, value: Any) -> None:
        """mk-2 measurement switch for paired same-server A/Bs: sets SGLANG_MK2_K2B (0/1),
        then recaptures the target's decode / verify CUDA graphs, where the packed MXFP8
        decode MoE picks stock (gate + route + MoE) or K2b (router grid + MoE). Idle only."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be the integer 0 or 1, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_mk2_k2b(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        before = envs.SGLANG_MK2_K2B.get()
        envs.SGLANG_MK2_K2B.set(int(value))
        self.scheduler.wait_for_launched_forward()
        flashinfer_trtllm.mk2_k2b_engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; K2b calls while capturing: "
            f"{flashinfer_trtllm.mk2_k2b_engaged_calls}"
        )
        return None

    def _validate_tpmk_front(self, key: str, value: Any) -> None:
        """tpmk-2 measurement switch for paired same-server A/Bs: 1 sets SGLANG_GLM54_MEGA_FRONT=2
        (the persistent front_tc), 0 sets it to 0 (stock), then recaptures the target's decode /
        verify CUDA graphs. Draft graphs stay as booted. Idle only; never set it in recipes."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be the integer 0 or 1, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_tpmk_front(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.kernel_plugins.nvidia import glm_loop_front_binding

        before = envs.SGLANG_GLM54_MEGA_FRONT.get()
        envs.SGLANG_GLM54_MEGA_FRONT.set(2 if int(value) == 1 else 0)
        self.scheduler.wait_for_launched_forward()
        glm_loop_front_binding.engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: SGLANG_GLM54_MEGA_FRONT {before} -> "
            f"{envs.SGLANG_GLM54_MEGA_FRONT.get()}; target decode/verify graphs recaptured "
            f"in {time.perf_counter() - t0:.1f} s; front calls while capturing: "
            f"{glm_loop_front_binding.engaged_calls}"
        )
        return None

    def _validate_plmk2_back(self, key: str, value: Any) -> None:
        """plmk-2 measurement switch for paired same-server A/Bs: sets SGLANG_PLMK2_BACK (0/1/2), then
        recaptures the target's decode / verify CUDA graphs, where the fused back pair (W_UV + MXFP8 +
        o_proj + push; 2: the SGLANG_PLMK2_BACK_IMPL arm) engages or not. Idle only."""
        if isinstance(value, bool) or value not in (0, 1, 2):
            raise UpdateRejected(f"{key} must be the integer 0, 1 or 2, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_plmk2_back(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.kernel_plugins.nvidia import plmk2_back_binding

        before = envs.SGLANG_PLMK2_BACK.get()
        envs.SGLANG_PLMK2_BACK.set(int(value))
        self.scheduler.wait_for_launched_forward()
        plmk2_back_binding.engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; fused back calls while capturing: "
            f"{plmk2_back_binding.engaged_calls}"
        )
        return None

    def _validate_moek_c1(self, key: str, value: Any) -> None:
        """moek-1 measurement switch for same-server A/Bs: sets SGLANG_MOEK_C1 (0/1), then recaptures the
        target's decode / verify CUDA graphs, where the K2b MoE takes fc2_prefetch 4 or 4 | 256 (C1, FC2
        run-ahead; bit-exact). Only acts with SGLANG_MK2_K2B=1. Idle only."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be the integer 0 or 1, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _validate_moek3_cm(self, key: str, value: Any) -> None:
        """moek3_cm: as moek_c1 (idle only), plus 3 = cmx-1's CM-3 (clusters of 3, engaged up to num_v 46 on
        GB300) for launches of >= SGLANG_MOEK3_CM3_MIN_ROWS rows, CM-4 below."""
        if isinstance(value, bool) or value not in (0, 1, 3):
            raise UpdateRejected(f"{key} must be the integer 0, 1 or 3, got {value!r}.")
        self._validate_moek_c1(key, 0)

    def _apply_moek_c1(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        before = envs.SGLANG_MOEK_C1.get()
        envs.SGLANG_MOEK_C1.set(int(value))
        self.scheduler.wait_for_launched_forward()
        flashinfer_trtllm.mk2_k2b_engaged_calls = 0
        flashinfer_trtllm.moek_c1_engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; K2b calls while capturing: "
            f"{flashinfer_trtllm.mk2_k2b_engaged_calls}, of which run-ahead: "
            f"{flashinfer_trtllm.moek_c1_engaged_calls}"
        )
        return None

    def _apply_moek2_t1(self, key: str, value: Any) -> None:
        """moek-2 T1 measurement switch (validated as moek_c1: 0/1, idle only): sets SGLANG_MOEK2_T1, then
        recaptures the target's decode / verify CUDA graphs (K2b fc2_prefetch | 32768: the n_tok-guarded MXFP8
        FC1 epilogue; bit-exact). Only acts with SGLANG_MK2_K2B=1."""
        import time

        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        before = envs.SGLANG_MOEK2_T1.get()
        envs.SGLANG_MOEK2_T1.set(int(value))
        self.scheduler.wait_for_launched_forward()
        flashinfer_trtllm.mk2_k2b_engaged_calls = 0
        flashinfer_trtllm.moek2_t1_engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; K2b calls while capturing: "
            f"{flashinfer_trtllm.mk2_k2b_engaged_calls}, of which n_tok guard: "
            f"{flashinfer_trtllm.moek2_t1_engaged_calls}"
        )
        return None

    def _validate_depmk_back(self, key: str, value: Any) -> None:
        """depmk-1 measurement switch for paired same-server A/Bs: sets SGLANG_DEPMK_BACK (0 stock, 1 the
        DEP back pair = W_UV + MXFP8 + o_proj in one persistent kernel, 2 the pair + the h64 attention's PDL
        trigger at entry; + 4: depmk-2's DepBack-wide at 17-128 rows; + 8 with 4: its attention trigger at entry + L2
        prefetch; + 16 / 32 with 4: the o_proj kernel DBW-O2 2x4 / 3x8; + 64 / 128 / 192 with 8: that prefetch off / a
        quarter / an eighth; + 512 with 4: wide only to 64 rows), then recaptures the target's decode / verify
        CUDA graphs. Draft graphs stay as booted. Idle only; needs control requests broadcast over the TP group (the
        recapture runs collectives on every rank)."""
        ok_vals = (0, 1, 2) + tuple(b + w for w in (4, 12, 20, 28, 36, 44) for b in (0, 1, 2)) + tuple(
            b + w + p for p in (64, 128, 192) for w in (12, 28, 44) for b in (0, 1, 2))
        ok_vals += tuple(v + 512 for v in ok_vals if v & 4)
        if isinstance(value, bool) or value not in ok_vals:
            raise UpdateRejected(f"{key} must be one of {ok_vals}, got {value!r}.")
        from sglang.srt.runtime_context import is_control_broadcast_local

        if is_control_broadcast_local():
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_depmk_back(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.kernel_plugins.nvidia import depmk_back_binding

        before = envs.SGLANG_DEPMK_BACK.get()
        envs.SGLANG_DEPMK_BACK.set(int(value))
        self.scheduler.wait_for_launched_forward()
        depmk_back_binding.engaged_calls = 0
        depmk_back_binding.wide_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; DEP back calls while capturing: "
            f"{depmk_back_binding.engaged_calls}, wide {depmk_back_binding.wide_calls}"
        )
        return None

    def _validate_pfk5_glue(self, key: str, value: Any) -> None:
        """pfk-5 measurement switch for paired same-server A/Bs: sets the SGLANG_PFK5_GLUE value
        (bit 0: R1 born-fp8 CP prefill query, bit 1: R2 W_UV + MXFP8 o_proj input, bit 2: the
        multi-row Hadamard launch, bits 4-7: SMs the persistent kernels leave free, / 8), then
        releases and recaptures the target's prefill CUDA graphs, where the gates decide. Idle only."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 256:
            raise UpdateRejected(
                f"{key} must be an integer in [0, 256) (bits 0-1: R1/R2, bit 2: multi-row "
                f"Hadamard, bits 4-7: free SMs / 8), got {value!r}."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_pfk5_glue(self, key: str, value: Any) -> None:
        import gc
        import time

        import torch

        from sglang.kernels.ops.gemm import pfk5_glue

        before = pfk5_glue.set_glue_mask(int(value))
        self.scheduler.wait_for_launched_forward()
        runner = self.scheduler.tp_worker.model_runner
        old = runner.prefill_cuda_graph_runner
        if old is None or old is runner.eager_runner:
            logger.info(f"{key}: {before} -> {int(value)}; eager prefill, nothing to recapture")
            return None
        pfk5_glue.CALLS.clear()
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        old.backend.cleanup()
        runner.prefill_cuda_graph_runner = None
        del old
        torch.cuda.synchronize()
        frozen = gc.get_freeze_count() > 0
        gc.unfreeze()
        try:
            gc.collect()
            runner.init_prefill_cuda_graph()
            torch.cuda.synchronize()
        finally:
            if frozen:
                gc.freeze()
        logger.info(
            f"{key}: {before} -> {int(value)}; target prefill graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; fused calls while capturing: "
            f"{dict(pfk5_glue.CALLS)}"
        )
        return None

    def _validate_pfk8_ag(self, key: str, value: Any) -> None:
        """pfk-8 measurement switch for paired same-server A/Bs: 1 routes the CP MoE fp8 hidden
        AllGather through the zero-copy push slab (needs SGLANG_PFK8_AG_SLOT_MB at boot), 0 restores
        the stock path, U*1000 + B (U in 1/2/4/8, B in 1..128) turns it on with B blocks and unroll U;
        then releases and recaptures the target's prefill CUDA graphs. Idle only."""
        ok = isinstance(value, int) and not isinstance(value, bool)
        if ok and value not in (0, 1):
            ok = value // 1000 in (1, 2, 4, 8) and 1 <= value % 1000 <= 128
        if not ok:
            raise UpdateRejected(
                f"{key} must be 0, 1 or unroll*1000 + blocks (unroll 1/2/4/8, blocks 1..128), got {value!r}."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_pfk8_ag(self, key: str, value: Any) -> None:
        import gc
        import time

        import torch

        from sglang.srt.layers.cp import cp_mnnvl_comm

        v = int(value)
        before = cp_mnnvl_comm.set_push_ag_enabled(
            v != 0, blocks=v % 1000 if v > 1 else 0, unroll=v // 1000 if v > 1 else 0
        )
        self.scheduler.wait_for_launched_forward()
        runner = self.scheduler.tp_worker.model_runner
        old = runner.prefill_cuda_graph_runner
        if old is None or old is runner.eager_runner:
            logger.info(f"{key}: {int(before)} -> {int(value)}; eager prefill, nothing to recapture")
            return None
        cp_mnnvl_comm.PUSH_CALLS["push"] = 0
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        old.backend.cleanup()
        runner.prefill_cuda_graph_runner = None
        del old
        torch.cuda.synchronize()
        frozen = gc.get_freeze_count() > 0
        gc.unfreeze()
        try:
            gc.collect()
            runner.init_prefill_cuda_graph()
            torch.cuda.synchronize()
        finally:
            if frozen:
                gc.freeze()
        logger.info(
            f"{key}: {int(before)} -> {int(value)} (blocks, unroll {cp_mnnvl_comm.push_ag_config()}); "
            f"target prefill graphs recaptured in {time.perf_counter() - t0:.1f} s; push calls while "
            f"capturing: {dict(cp_mnnvl_comm.PUSH_CALLS)}"
        )
        return None

    def _apply_moek3_cm(self, key: str, value: Any) -> None:
        """moek-3 CM measurement switch (validated as moek_c1: 0/1, idle only): sets SGLANG_MOEK3_CM, then
        recaptures the target's decode / verify CUDA graphs (K2b fc2_prefetch | 262144 on TP16-shaped layers: the
        per-expert cluster MoE; FC1 K-split = one fp32 add, Q2). Only acts with SGLANG_MK2_K2B=1."""
        import time

        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        before = envs.SGLANG_MOEK3_CM.get()
        envs.SGLANG_MOEK3_CM.set(int(value))
        self.scheduler.wait_for_launched_forward()
        flashinfer_trtllm.mk2_k2b_engaged_calls = 0
        flashinfer_trtllm.moek3_cm_engaged_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; K2b calls while capturing: "
            f"{flashinfer_trtllm.mk2_k2b_engaged_calls}, of which CM: "
            f"{flashinfer_trtllm.moek3_cm_engaged_calls}"
        )
        return None

    def _validate_absorb_under_indexer(self, key: str, value: Any) -> None:
        if isinstance(value, bool) or value not in (0, 1, 2):
            raise UpdateRejected(f"{key} must be the integer 0, 1 or 2, got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_absorb_under_indexer(self, key: str, value: Any) -> None:
        """idxtp-1 measurement switch (0/1/2, idle only): sets SGLANG_IDXTP_ABSORB_UNDER_INDEXER, then
        recaptures the target's decode / verify CUDA graphs, where the indexer layers' q_b_proj + W_UK /
        decode prep run on alt_stream under the indexer's top-k (1), under its logits + top-k (2) or after it
        on the main stream (0). Same kernels; bitwise."""
        import time

        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla,
        )

        before = envs.SGLANG_IDXTP_ABSORB_UNDER_INDEXER.get()
        envs.SGLANG_IDXTP_ABSORB_UNDER_INDEXER.set(int(value))
        self.scheduler.wait_for_launched_forward()
        forward_mla.absorb_under_indexer_engaged_calls = 0
        forward_mla.absorb_under_indexer_after_logits_calls = 0
        t0 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {int(before)} -> {int(value)}; target decode/verify graphs recaptured in "
            f"{time.perf_counter() - t0:.1f} s; indexer layers with the absorb on alt_stream while "
            f"capturing: {forward_mla.absorb_under_indexer_engaged_calls} (alt also after the logits: "
            f"{forward_mla.absorb_under_indexer_after_logits_calls})"
        )
        return None

    # ---- engine-4 (v7.6k) runtime keys for boot-time envs (same-server A/Bs; a recipe sets the env instead) ----

    def _validate_recapture_flag(self, key: str, value: Any) -> None:
        """moemk_pair_route / push_ar_early_tail / k2b_aux_split / l3cmb1_padpush: 0 or 1, idle only, control requests broadcast
        over the TP group (the switch recaptures graphs, which runs collectives on every rank)."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be the integer 0 or 1, got {value!r}.")
        from sglang.srt.runtime_context import is_control_broadcast_local

        if is_control_broadcast_local():
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _recapture_draft_and_target(self):
        """Recapture the draft decode / draft-extend graphs (as EagleDraftWorker.init_cuda_graphs and the dftd
        switch), then the target's decode / verify graphs, so every captured launch reads the current env, as a
        boot with that env would. Returns (draft recaptured, draft seconds, target seconds)."""
        import time

        t0 = time.perf_counter()
        spec = getattr(self.scheduler, "draft_worker", None)
        dw = getattr(spec, "_draft_worker", None)
        draft_done = False
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
            draft_done = True
        t1 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        return draft_done, t1 - t0, time.perf_counter() - t1

    def _apply_moemk_pair_route(self, key: str, value: Any) -> None:
        """moemk-1 b (SGLANG_MOEMK_PAIR_ROUTE, read per K2b call at capture): sets the env, recaptures the
        draft and target decode graphs and logs the K2b calls that took the CTA-pair route (rows > 8, not CM).
        Bit-exact. Only acts with SGLANG_MK2_K2B=1."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        before = envs.SGLANG_MOEMK_PAIR_ROUTE.get()
        envs.SGLANG_MOEMK_PAIR_ROUTE.set(int(value))
        self.scheduler.wait_for_launched_forward()
        flashinfer_trtllm.mk2_k2b_engaged_calls = 0
        flashinfer_trtllm.moemk_pair_engaged_calls = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; K2b calls while capturing: "
            f"{flashinfer_trtllm.mk2_k2b_engaged_calls}, of which pair route: "
            f"{flashinfer_trtllm.moemk_pair_engaged_calls}"
        )
        return None

    def _validate_l3cmb1_attn(self, key: str, value: Any) -> None:
        """l3cmb1_attn: bitmask 0..7 (1 = PADpush, 2 = QSpread, 4 = gather4), otherwise as the recapture flags (idle
        only, control requests broadcast)."""
        if isinstance(value, bool) or value not in range(8):
            raise UpdateRejected(
                f"{key} must be an integer 0..7 (1 = padpush, 2 = qspread, 4 = gather4), got {value!r}."
            )
        self._validate_recapture_flag(key, 0)

    def _apply_l3cmb1_attn(self, key: str, value: Any) -> None:
        """l3cmb-1 attention prologue/merge items, one recapture for all: SGLANG_L3CMB1_PADPUSH = bit 0,
        SGLANG_L3CMB1_QSPREAD = bit 1, SGLANG_L3CMB1_G4 = bit 2 (all read per GLM LoopLM fp8 sparse decode call at
        capture); logs the calls that took each while capturing. Bitwise."""
        from sglang.kernels.ops.attention import glm_loop_fp8_sparse_decode as fp8_decode

        before = (
            int(envs.SGLANG_L3CMB1_PADPUSH.get())
            | (int(envs.SGLANG_L3CMB1_QSPREAD.get()) << 1)
            | (int(envs.SGLANG_L3CMB1_G4.get()) << 2)
        )
        envs.SGLANG_L3CMB1_PADPUSH.set(bool(value & 1))
        envs.SGLANG_L3CMB1_QSPREAD.set(bool(value & 2))
        envs.SGLANG_L3CMB1_G4.set(bool(value & 4))
        self.scheduler.wait_for_launched_forward()
        fp8_decode.padpush_calls = 0
        fp8_decode.qspread_calls = 0
        fp8_decode.g4_calls = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; l3cmb1 attention calls while capturing: padpush "
            f"{fp8_decode.padpush_calls}, qspread {fp8_decode.qspread_calls}, g4 {fp8_decode.g4_calls}"
        )
        return None

    def _apply_l3cmb1_padpush(self, key: str, value: Any) -> None:
        """l3cmb-1 PADpush (SGLANG_L3CMB1_PADPUSH, read per GLM LoopLM fp8 sparse decode call at capture): sets the
        env, recaptures the draft and target decode graphs and logs the attention calls that took the padding-skip
        merge while capturing (TP16 only: 4 local heads in an 8-head group). Bitwise."""
        from sglang.kernels.ops.attention import glm_loop_fp8_sparse_decode as fp8_decode

        before = envs.SGLANG_L3CMB1_PADPUSH.get()
        envs.SGLANG_L3CMB1_PADPUSH.set(bool(value))
        self.scheduler.wait_for_launched_forward()
        fp8_decode.padpush_calls = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {int(before)} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; l3cmb1 padpush attention calls while capturing: "
            f"{fp8_decode.padpush_calls}"
        )
        return None

    def _apply_push_ar_early_tail(self, key: str, value: Any) -> None:
        """hop-1 push AR early tail (SGLANG_PUSH_AR_EARLY_TAIL, read by the C++ launcher at every host launch):
        sets the env in this rank's process (every TP rank takes the request), recaptures the draft and target
        decode graphs and logs the push launches that carried it while capturing. Eager launches follow the env
        at once; captured prefill graphs (if any hold push launches) keep their boot value. Bitwise."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        before = envs.SGLANG_PUSH_AR_EARLY_TAIL.get()
        envs.SGLANG_PUSH_AR_EARLY_TAIL.set(int(value))
        self.scheduler.wait_for_launched_forward()
        push.early_tail_launches = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; push AR launches with the early tail while "
            f"capturing: {push.early_tail_launches}"
        )
        return None

    def _apply_k2b_aux_split(self, key: str, value: Any) -> None:
        """hop-1 K2b router aux split (SGLANG_K2B_AUX_SPLIT, read by the C++ launcher at every host launch): sets
        the env in this rank's process, recaptures the draft and target decode graphs and logs the K2b launches
        that carried it while capturing. Bitwise. Only acts with SGLANG_MK2_K2B=1."""
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        before = envs.SGLANG_K2B_AUX_SPLIT.get()
        envs.SGLANG_K2B_AUX_SPLIT.set(int(value))
        self.scheduler.wait_for_launched_forward()
        fp8_block_decode_moe.k2b_aux_split_launches = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; K2b launches with the aux split while capturing: "
            f"{fp8_block_decode_moe.k2b_aux_split_launches}"
        )
        return None

    def _validate_push_ar_late_trigger(self, key: str, value: Any) -> None:
        """egranr-1 RSflag (SGLANG_PUSH_AR_LATE_TRIGGER): a bit mask in [0, 15] (late = after the poll: 1 pushing 1-shot
        push AR kernels, e.g. the MoE-finalize hop1, 2 pre-pushed ones, hop2; early = at entry: 4 / 8 for the same
        classes), then the recapture switches' checks (idle only, control requests broadcast over the TP group)."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 15:
            raise UpdateRejected(f"{key} must be an integer in [0, 15], got {value!r}.")
        self._validate_recapture_flag(key, 0)

    def _apply_push_ar_late_trigger(self, key: str, value: Any) -> None:
        """egranr-1 RSflag push AR late trigger (SGLANG_PUSH_AR_LATE_TRIGGER, read by the C++ launcher at every host
        launch): the 1-shot TRIGGER_AFTER_PUSH kernels release their dependent grid at the point the mask selects
        (late: after the poll; early: at kernel entry) instead of after the push. Sets the env in this rank's process, recaptures the draft and target decode graphs and logs the
        push launches made with the env nonzero while capturing. Bitwise (only the dependent's launch moves)."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        before = envs.SGLANG_PUSH_AR_LATE_TRIGGER.get()
        envs.SGLANG_PUSH_AR_LATE_TRIGGER.set(int(value))
        self.scheduler.wait_for_launched_forward()
        push.late_trigger_launches = 0
        draft_done, td, tt = self._recapture_draft_and_target()
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in {td:.1f} s, "
            f"target decode/verify graphs in {tt:.1f} s; push AR launches with the late-trigger env nonzero "
            f"while capturing: {push.late_trigger_launches}"
        )
        return None

    def _validate_hit_loss_requeries(self, key: str, value: Any) -> None:
        """l3fix-1 SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES (read on every call, scheduler
        _prefetch_after_device_hit_loss): an integer budget in [0, 64]; 0 = off. Idle only, so every rank of the
        tree group switches between the same two requests."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 64:
            raise UpdateRejected(f"{key} must be an integer in [0, 64], got {value!r}.")
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_hit_loss_requeries(self, key: str, value: Any) -> None:
        before = envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.get()
        envs.SGLANG_HICACHE_STORAGE_HIT_LOSS_REQUERIES.set(int(value))
        logger.info(f"{key}: {before} -> {int(value)} (read per re-query decision)")
        return None

    def _validate_forget_on_reload(self, key: str, value: Any) -> None:
        """l3fix-1 SGLANG_HICACHE_EXCLUSIVE_L3_FORGET_ON_RELOAD, read once at the exclusive-L3 tracker's start:
        0 or 1 sets tracker.forget_on_reload on this rank's tree. Needs an active exclusive L3 tracker
        (--enable-hicache-exclusive-l3). Idle only."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be the integer 0 or 1, got {value!r}.")
        if getattr(self.scheduler.tree_cache, "_exclusive_l3", None) is None:
            raise UpdateRejected(
                f"{key} needs an active exclusive L3 tracker (--enable-hicache-exclusive-l3)."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_forget_on_reload(self, key: str, value: Any) -> None:
        tracker = self.scheduler.tree_cache._exclusive_l3
        before = int(tracker.forget_on_reload)
        tracker.forget_on_reload = bool(value)
        envs.SGLANG_HICACHE_EXCLUSIVE_L3_FORGET_ON_RELOAD.set(bool(value))
        logger.info(
            f"{key}: {before} -> {int(value)}; reload_forgotten_tokens so far "
            f"{tracker.counters.reload_forgotten_tokens}"
        )
        return None

    def _validate_mtpk2_draft_tail(self, key: str, value: Any) -> None:
        """mtpk-2 (M4 B) measurement switch for same-server A/Bs, never in a recipe: sets
        SGLANG_MTPK_DRAFT_TAIL (0 = stock draft tail, 1 = the fused b1 tail: argmax chain steps and, under
        --speculative-use-rejection-sampling, probabilistic Gumbel steps + one q build), then recaptures the draft
        graphs. The binding exists only when the env was present at boot. Idle only."""
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be 0 or 1, got {value!r}.")
        from sglang.srt.kernel_plugins.nvidia import mtpk_draft_tail_binding

        if mtpk_draft_tail_binding.bound is None:
            raise UpdateRejected(
                f"{key}: no draft tail binding (boot with SGLANG_MTPK_DRAFT_TAIL=0 present; see the bind log)."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_mtpk2_draft_tail(self, key: str, value: Any) -> None:
        import os
        import time

        from sglang.srt.kernel_plugins.nvidia import mtpk_draft_tail_binding as dtb

        before = os.environ.get(dtb.ENV)
        os.environ[dtb.ENV] = str(int(value))
        self.scheduler.wait_for_launched_forward()
        calls0, prob0 = dtb.engaged_calls, dtb.engaged_prob_calls
        t0 = time.perf_counter()
        spec = self.scheduler.draft_worker
        dw = getattr(spec, "_draft_worker", None)
        draft_done = False
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
            draft_done = True
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} in "
            f"{time.perf_counter() - t0:.1f} s; fused tail steps built while capturing: "
            f"{dtb.engaged_calls - calls0} (probabilistic {dtb.engaged_prob_calls - prob0})"
        )
        return None

    def _validate_dftd(self, key: str, value: Any) -> None:
        """dftd measurement switch for same-server A/Bs: sets the SGLANG_DFTD mask
        (sglang/srt/utils/dftd_flags.py), then recaptures the draft decode /
        draft-extend graphs and the target decode / verify graphs. Idle only."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 512:
            raise UpdateRejected(f"{key} must be an integer mask in [0, 512), got {value!r}.")
        from sglang.srt.runtime_context import is_control_broadcast_local

        if is_control_broadcast_local():
            # The switch recaptures graphs (GPU + gloo collectives), so every rank must
            # take it in the same scheduler iteration. With local control broadcast each
            # DP group receives control requests on its own, a rank can start the
            # recapture while the others sit in the per-iteration DP sync, and both hang
            # (dftd-ab3 / dftd-ab32, 12-29 02:28Z). Every rank sees the same setting, so
            # every rank rejects.
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_dftd(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.utils import dftd_flags

        self.scheduler.wait_for_launched_forward()
        report = dftd_flags.selftest_report(reset=True)
        before = dftd_flags.set_flags(int(value))
        t0 = time.perf_counter()
        spec = self.scheduler.draft_worker
        dw = getattr(spec, "_draft_worker", None)
        draft_done = False
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            # As EagleDraftWorker.init_cuda_graphs.
            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
            draft_done = True
        t1 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: selftest over mask {before}: {report}"
        )
        logger.info(
            f"{key}: {before} -> {int(value)}; draft graphs recaptured={draft_done} "
            f"in {t1 - t0:.1f} s, target decode/verify graphs in "
            f"{time.perf_counter() - t1:.1f} s"
        )
        return None

    # h64fb-1 (audit-23 F4) measurement switch, same-server A/Bs only (never in a recipe):
    #   1 = the booted h64 path (fused 64-head FP8-query decode on; SGLANG_BMM_SMALL_M_H64 as booted)
    #   0 = SGLANG_ENABLE_GLM_LOOP_FUSED_H64_DECODE=0 on every DSA backend, SGLANG_BMM_SMALL_M_H64=0 (the =0 twin)
    #   2 = 0 + h64fb ROUTE (<= 16-row 64-head calls on trtllm-gen, not the BF16 split-K decode)
    #   3 = 2 + h64fb FEED (the DEP front / F2a prep feed trtllm-gen; SGLANG_BMM_SMALL_M_H64 as booted)
    #   4 = 0 + FEED only (fed calls on trtllm-gen; unfed <= 16-row calls keep the split-K decode)
    # Recaptures the draft and target decode graphs (as dftd). Idle only.
    _H64FB_VALUES = {0: (False, 0), 1: (True, 0), 2: (False, 1), 3: (False, 3), 4: (False, 2)}

    def _h64fb_dsa_backends(self):
        """Every DeepseekSparseAttnBackend of this rank (target + draft): an attribute walk from the
        target model runner and the draft worker plus a gc scan under gc.unfreeze (sglang freezes its
        startup objects; depmk-1's depmk_h64 v5). Cached after the first find."""
        cached = getattr(self, "_h64fb_dsa_found", None)
        if cached:
            return cached
        import gc

        import torch

        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        found, seen = {}, set()
        stack = [
            (r, 0)
            for r in (self.scheduler.tp_worker.model_runner, self.scheduler.draft_worker)
            if r is not None
        ]
        while stack:
            o, d = stack.pop()
            if id(o) in seen:
                continue
            seen.add(id(o))
            try:
                if isinstance(o, DeepseekSparseAttnBackend):
                    found[id(o)] = o
                if d >= 7 or isinstance(
                    o, (torch.Tensor, torch.nn.Module, str, bytes, int, float, bool, type)
                ):
                    continue
                if isinstance(o, dict):
                    vals = list(o.values()) if len(o) <= 4096 else []
                elif isinstance(o, (list, tuple, set, frozenset)):
                    vals = list(o) if len(o) <= 4096 else []
                else:
                    dct = getattr(o, "__dict__", None)
                    vals = list(dct.values()) if isinstance(dct, dict) else []
            except Exception:  # noqa: BLE001
                continue
            stack.extend((v, d + 1) for v in vals)
        n_walk = len(found)
        n_frozen = gc.get_freeze_count()
        if n_frozen:
            gc.unfreeze()
        try:
            for o in gc.get_objects():
                try:
                    if isinstance(o, DeepseekSparseAttnBackend):
                        found[id(o)] = o
                except Exception:  # noqa: BLE001
                    continue
        finally:
            if n_frozen:
                gc.freeze()
        self._h64fb_dsa_found = list(found.values())
        logger.info(
            f"h64fb: DSA backends found by the walk {n_walk}, total {len(found)} "
            f"(frozen objects {n_frozen})"
        )
        return self._h64fb_dsa_found

    def _validate_mtpk2_air_fused(self, key: str, value: Any) -> None:
        """mtpk-2 (M4 F1b) measurement switch for same-server A/Bs: sets SGLANG_MTPK2_AIR_FUSED
        (0 = stock FlashInfer 4-launch search; 8 or 16 = the bitwise cluster search with that
        many CTAs per row), read at every eager verify call. Idle only. Refused while the EAGLE
        post-verify CUDA graphs are on (they keep whichever search was captured)."""
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 8, 16):
            raise UpdateRejected(f"{key} must be 0, 8 or 16, got {value!r}.")
        if envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get():
            raise UpdateRejected(
                f"{key}: SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH is on; restart instead."
            )
        if not self.scheduler.is_fully_idle():
            raise UpdateRejected(
                f"Updating {key} is rejected while requests are in flight; retry "
                "once the server is idle."
            )

    def _apply_mtpk2_air_fused(self, key: str, value: Any) -> None:
        before = envs.SGLANG_MTPK2_AIR_FUSED.get()
        self.scheduler.wait_for_launched_forward()
        envs.SGLANG_MTPK2_AIR_FUSED.set(int(value))
        logger.info(f"{key}: {before} -> {int(value)} (AIR top-p search: 0 stock, else cluster CTAs per row)")
        return None

    def _validate_h64fb(self, key: str, value: Any) -> None:
        if isinstance(value, bool) or value not in self._H64FB_VALUES:
            raise UpdateRejected(
                f"{key} must be one of {sorted(self._H64FB_VALUES)}, got {value!r}."
            )
        self._validate_dftd("dftd", 0)
        if not self._h64fb_dsa_backends():
            raise UpdateRejected(f"{key}: no DeepseekSparseAttnBackend on this rank.")

    def _apply_h64fb(self, key: str, value: Any) -> None:
        import os
        import time

        from sglang.srt.layers.attention.dsa import dsa_loop

        self.scheduler.wait_for_launched_forward()
        if not hasattr(self, "_h64fb_bmm_booted"):
            self._h64fb_bmm_booted = os.environ.get("SGLANG_BMM_SMALL_M_H64")
        on, mode = self._H64FB_VALUES[int(value)]
        booted = self._h64fb_bmm_booted
        if (on or mode & dsa_loop.H64FB_FEED) and booted is not None:
            os.environ["SGLANG_BMM_SMALL_M_H64"] = booted
        elif on or mode & dsa_loop.H64FB_FEED:
            os.environ.pop("SGLANG_BMM_SMALL_M_H64", None)
        else:
            os.environ["SGLANG_BMM_SMALL_M_H64"] = "0"
        envs.SGLANG_ENABLE_GLM_LOOP_FUSED_H64_DECODE.set(on)
        dsa_loop.h64fb_mode = mode
        backends = self._h64fb_dsa_backends()
        for o in backends:
            o.loop_fused_h64_decode = on
        t0 = time.perf_counter()
        spec = self.scheduler.draft_worker
        dw = getattr(spec, "_draft_worker", None)
        draft_done = False
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
            draft_done = True
        t1 = time.perf_counter()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: -> {int(value)} (h64 {'on' if on else 'off'}, SGLANG_H64FB mode {mode}) on "
            f"{len(backends)} DSA backends, SGLANG_BMM_SMALL_M_H64="
            f"{os.environ.get('SGLANG_BMM_SMALL_M_H64')}; draft graphs recaptured={draft_done} "
            f"in {t1 - t0:.1f} s, target decode/verify graphs in {time.perf_counter() - t1:.1f} s"
        )
        return None

    # dftd-1 EPLB measurement switches (same-server A/Bs only; default-off, never in a recipe).
    def _validate_dftd_eplb_stat(self, key: str, value: Any) -> None:
        """1: MegaMoE counts the EPLB load in-kernel for fp8xfp4 and fp8xfp8 (the
        fix); 0: fp8xfp4 only (stock; fp8xfp8 layers use the recorder's top-k
        count). Recaptures the graphs as the dftd switch does. Idle only."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be 0 or 1, got {value!r}.")
        self._validate_dftd("dftd", 0)

    def _apply_dftd_eplb_stat(self, key: str, value: Any) -> None:
        import time

        from sglang.srt.layers.moe import mega_moe

        self.scheduler.wait_for_launched_forward()
        before = mega_moe._EPLB_KERNEL_STATS_MMA_TYPES
        mega_moe._EPLB_KERNEL_STATS_MMA_TYPES = (
            ("fp8xfp4", "fp8xfp8") if int(value) else ("fp8xfp4",)
        )
        t0 = time.perf_counter()
        spec = self.scheduler.draft_worker
        dw = getattr(spec, "_draft_worker", None)
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {mega_moe._EPLB_KERNEL_STATS_MMA_TYPES}; graphs "
            f"recaptured in {time.perf_counter() - t0:.1f} s"
        )
        return None

    # engine-1 measurement switch (same-server A/Bs only; never in a recipe).
    def _validate_dg_mega_moe_wide_tile(self, key: str, value: Any) -> None:
        """Sets DG_MEGA_MOE_DECODE_WIDE_TILE (DeepGEMM MegaMoE decode BLOCK_M rule for
        MXFP8FP4 at <= 16 local experts: 1 on, the default; 0 the mean-sized tile) in
        every rank's process, then recaptures the graphs as the dftd switch does. The
        MegaMoE buffers are sized for every candidate BLOCK_M. Idle only."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be 0 or 1, got {value!r}.")
        self._validate_dftd("dftd", 0)

    def _apply_dg_mega_moe_wide_tile(self, key: str, value: Any) -> None:
        import os
        import time

        self.scheduler.wait_for_launched_forward()
        before = os.environ.get("DG_MEGA_MOE_DECODE_WIDE_TILE", "1")
        os.environ["DG_MEGA_MOE_DECODE_WIDE_TILE"] = str(int(value))
        probe = _dg_decode_block_m_probe()
        t0 = time.perf_counter()
        spec = self.scheduler.draft_worker
        dw = getattr(spec, "_draft_worker", None)
        if dw is not None and hasattr(dw, "_capture_cuda_graphs"):
            from sglang.srt.configs.model_execution import draft_model_scope
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

            with (
                draft_pp_context(),
                draft_tp_context(dw.parallel_layout),
                draft_model_scope(),
            ):
                dw._capture_cuda_graphs()
        self.scheduler.tp_worker.model_runner.recapture_decode_cuda_graph()
        logger.info(
            f"{key}: {before} -> {int(value)}; DeepGEMM decode BLOCK_M now {probe}; "
            f"graphs recaptured in {time.perf_counter() - t0:.1f} s"
        )
        return None

    # eplb-1 non-blocking EPLB switch (SGLANG_EPLB_NONBLOCKING=1; same-server A/Bs and tests, never in a recipe).
    def _validate_eplb_nb_place(self, key: str, value: Any) -> None:
        """Queue a non-blocking placement transition; it starts at the next forward pass on every rank and moves
        one MoE layer every ~2 passes while requests keep decoding. 0: trivial placement; 1: the engine's own
        placement from its live recorder window; 2: re-install the last recorder placement; >= 100: a seeded
        random permutation (exactness tests)."""
        if isinstance(value, bool) or not isinstance(value, int) or not (value in (0, 1, 2) or value >= 100):
            raise UpdateRejected(f"{key} must be 0, 1, 2 or an int >= 100, got {value!r}.")
        mgr = self.scheduler.tp_worker.model_runner.eplb_manager
        if mgr is None or mgr.nonblocking is None:
            raise UpdateRejected(f"{key} needs --enable-eplb and SGLANG_EPLB_NONBLOCKING=1.")
        from sglang.srt.runtime_context import is_control_broadcast_local

        if is_control_broadcast_local():
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )

    def _apply_eplb_nb_place(self, key: str, value: Any) -> None:
        mgr = self.scheduler.tp_worker.model_runner.eplb_manager
        mgr.request_nonblocking(int(value))
        logger.info(f"{key}: queued non-blocking transition {int(value)}")
        return None

    def _validate_dftd_eplb_place(self, key: str, value: Any) -> None:
        """1: run the engine's own EPLB rebalance now (placement from its live
        recorder window, as the periodic trigger does); 0: restore the default
        (trivial) placement. Weights move as in a periodic rebalance, so requests
        may be in flight; every rank must take it in the same iteration."""
        if isinstance(value, bool) or value not in (0, 1):
            raise UpdateRejected(f"{key} must be 0 or 1, got {value!r}.")
        if self.scheduler.tp_worker.model_runner.eplb_manager is None:
            raise UpdateRejected(f"{key} needs --enable-eplb.")
        from sglang.srt.runtime_context import is_control_broadcast_local

        if is_control_broadcast_local():
            raise UpdateRejected(
                f"Updating {key} needs control requests broadcast over the TP group; "
                "start without --enable-dp-attention-local-control-broadcast."
            )

    def _apply_dftd_eplb_place(self, key: str, value: Any) -> None:
        import time

        import torch

        from sglang.srt.eplb.expert_location import ExpertLocationMetadata
        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )
        from sglang.srt.runtime_context import get_parallel

        self.scheduler.wait_for_launched_forward()
        mgr = self.scheduler.tp_worker.model_runner.eplb_manager
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if int(value):
            for _ in mgr.rebalance():
                pass
        else:
            meta = ExpertLocationMetadata.init_trivial(
                mgr._model_config, get_parallel().moe_ep_rank
            )
            for chunk in mgr._compute_update_layer_ids_chunks():
                mgr._update_chunk(meta, chunk, init_lplb_solvers, flat=False)
        torch.cuda.synchronize()
        logger.info(
            f"{key}: -> {int(value)} ({'engine rebalance' if int(value) else 'trivial'}) "
            f"in {(time.perf_counter() - t0) * 1e3:.1f} ms"
        )
        return None

    def _validate_dspark_budget_frac(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "set_dspark_forced_budget_frac")
        if value is not None and not (0.0 < float(value) <= 1.0):
            raise UpdateRejected(f"{key} must be in (0, 1] or null, got {value}.")
        simulate_acc_len = envs.SGLANG_SIMULATE_ACC_LEN.get()
        if value is not None and simulate_acc_len > 0 and simulate_acc_len != 1.0:
            # A pinned budget trims verify lengths, and a simulated correct_len
            # above 0 can run past them.
            raise UpdateRejected(
                f"{key} cannot pin a verify budget with "
                f"SGLANG_SIMULATE_ACC_LEN={simulate_acc_len}; use 1.0 or unset it."
            )

    def _apply_dspark_budget_frac(self, key: str, value: Any) -> None:
        # A worker command, not a server arg: keep it out of the override.
        self.scheduler.draft_worker.set_dspark_forced_budget_frac(
            None if value is None else float(value)
        )

    def _validate_dspark_clear_records(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "clear_info_records")

    def _apply_dspark_clear_records(self, key: str, value: Any) -> None:
        if value:
            self.scheduler.draft_worker.clear_info_records()

    def _require_dspark_worker(self, key: str, command: str) -> None:
        if not self.scheduler.spec_algorithm.is_dflash_family() or not hasattr(
            self.scheduler.draft_worker, command
        ):
            raise UpdateRejected(f"{key} requires a DSpark or DFLASH draft worker.")

    # ------------------------------------------------------------------ shared

    def _average_accept_length(self) -> Optional[float]:
        metrics_reporter = self.scheduler.metrics_reporter
        if (
            self.scheduler.spec_algorithm.is_none()
            or metrics_reporter.spec_total_num_forward_ct <= 0
        ):
            return None
        return (
            metrics_reporter.spec_total_num_accept_tokens
            / metrics_reporter.spec_total_num_forward_ct
        )

    def _has_active_sampling_mask_request(self) -> bool:
        """Whether any unfinished live request holds a sampling mask."""
        return any(
            req.return_sampling_mask and not req.finished()
            for reqs in self.scheduler.request_lists().values()
            for req in reqs
        )


class _UpdateHandler:
    def __init__(
        self,
        validate: Callable[[str, Any], None],
        apply: Callable[[str, Any], Optional[Dict[str, Any]]],
        accepts_none: bool = False,
    ) -> None:
        self.validate = validate
        self.apply = apply
        self.accepts_none = accepts_none


def _dg_decode_block_m_probe() -> str:
    """BLOCK_M DeepGEMM picks now for fp8xfp8 MegaMoE at 256 experts / top-8 over the
    ranks' EP width, at 13 / 16 / 19 rows x 8 tokens per rank (DEP16 B13-19 at K7):
    shows the env switch took effect in this process."""
    try:
        import deep_gemm

        from sglang.srt.runtime_context import get_parallel

        ranks = int(get_parallel().moe_ep_size or 1)
        out = []
        for b in (13, 16, 19):
            n = b * 8
            block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=ranks,
                num_experts=256,
                num_max_tokens_per_rank=8192,
                num_tokens=n,
                num_topk=8,
                mma_type="fp8xfp8",
            )
            out.append(f"B{b}:{block_m}")
        return f"EP{ranks} " + " ".join(out)
    except Exception as e:  # noqa: BLE001
        return f"probe failed: {e!r}"


def _override(key: str, value: Any) -> Dict[str, Any]:
    return {key: value}
