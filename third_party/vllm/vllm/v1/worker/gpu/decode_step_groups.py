# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch caps and KV reservations for the grouped-decode experiment."""

import ctypes
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request

MAX_STEPS = 16
UNKNOWN_REMAINING_CAP = 8


def require_device_early_return() -> Path:
    library = Path(os.environ["PREDBATCH_DECODE_LOOP_LIBRARY"]).resolve()
    api = ctypes.CDLL(str(library))
    for name in ("create_decode_step_loop", "read_decode_steps",
                 "launch_decode_step_loop", "destroy_decode_step_loop"):
        getattr(api, f"predbatch_{name}")
    return library


@dataclass
class DecodeStepGroup:
    cap: int
    eos_by_request: dict[str, int]
    limits_by_request: dict[str, int]
    kv_boundary: bool = False
    trace_offsets: dict[str, int] | None = None


@dataclass
class DecodeStepPolicy:
    cap: int = 1
    thresholds: list[int] | None = None
    batch_statistic: str | None = None
    replacement: str = "fcfs"
    eos_only: bool = False
    oracle: bool = False
    policy_preemptions: int = field(default=0, init=False)
    predictions_collected: int = field(default=0, init=False)
    kv_boundaries: int = field(default=0, init=False)
    shortened_tables: set[str] = field(default_factory=set, init=False)

    @property
    def is_adaptive(self) -> bool:
        return self.thresholds is not None or self.batch_statistic is not None

    @property
    def uses_extended_reservation(self) -> bool:
        return self.eos_only or self.batch_statistic is not None

    @classmethod
    def from_config(cls, vllm_config: "VllmConfig") -> "DecodeStepPolicy | None":
        options = vllm_config.additional_config
        if not isinstance(options, dict):
            return None
        raw = options.get("decode_step_groups")
        if raw is None:
            return None
        parallel = vllm_config.parallel_config
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or vllm_config.scheduler_config.max_num_seqs > 32
            or vllm_config.watermark_config is not None
            or vllm_config.scheduler_config.async_scheduling
            or vllm_config.scheduler_config.policy != "fcfs"
            or vllm_config.scheduler_config.scheduler_cls is not None
            or vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
            or vllm_config.ec_transfer_config is not None
            or vllm_config.lora_config is not None
            or vllm_config.aux_output_config.enabled
            or vllm_config.offload_config.uva.cpu_offload_gb
            or vllm_config.offload_config.prefetch.offload_group_size
            or vllm_config.model_config.is_encoder_decoder
            or vllm_config.model_config.masked_token_ids
            or vllm_config.model_config.logits_processors
        ):
            raise ValueError("Grouped decode requires the single-GPU FCFS benchmark configuration")
        policy = cls(**raw)
        if policy.replacement not in {"fcfs", "sjf", "sjf-nonpreemptive"}:
            raise ValueError("Unknown grouped decode replacement policy")
        if policy.replacement != "fcfs" and policy.thresholds is None:
            raise ValueError("SJF replacement requires an adaptive decode cap")
        if policy.eos_only and set(raw) != {"eos_only"}:
            raise ValueError("EOS-only decode cannot specify a cap or replacement policy")
        checkpoint = options.get("length_aware_scheduler", {}).get("predictor_checkpoint")
        if policy.batch_statistic is not None and (
            policy.batch_statistic not in {"minimum", "p10"}
            or policy.thresholds is not None
            or "cap" in raw
        ):
            raise ValueError("Choose one direct batch statistic without thresholds or a fixed cap")
        if policy.is_adaptive and not (checkpoint or policy.oracle):
            raise ValueError("Adaptive decode requires an MLP checkpoint or oracle")
        if policy.oracle and (
            not policy.is_adaptive
            or policy.replacement != "fcfs"
            or not vllm_config.model_config.enable_trace_replay
            or checkpoint
        ):
            raise ValueError("The oracle requires FCFS, an adaptive cap, and trace replay")
        if policy.thresholds is not None and (
            "cap" in raw
            or len(policy.thresholds) != 3
            or any(type(value) is not int or value < 1 for value in policy.thresholds)
            or sorted(set(policy.thresholds)) != policy.thresholds
        ):
            raise ValueError("Threshold-based decode requires three increasing thresholds")
        if type(policy.cap) is not int or policy.cap not in (1, 2, 4, 8, MAX_STEPS):
            raise ValueError("The fixed decode cap must be 1, 2, 4, 8 or 16")
        return policy

    def rank_for_schedule(self, scheduler: "Scheduler") -> None:
        if self.replacement == "fcfs" or not scheduler.waiting:
            return

        waiting = list(scheduler.waiting)
        # Reserve one opportunity to prefill a request whose length is unknown.
        probe = next(
            (req for req in waiting if req.predicted_total_output_tokens is None),
            None,
        )

        def priority(request):
            estimate = request.predicted_total_output_tokens
            remaining = (estimate or request.max_tokens) - request.num_output_tokens
            return request is not probe, max(1, remaining), request.arrival_time

        waiting.sort(key=priority)
        if self.replacement == "sjf":
            decoders = [
                req for req in scheduler.running
                if req.num_output_tokens > 0
                and req.num_computed_tokens == req.num_tokens - 1
            ]
            places = scheduler.max_num_active_reqs - len(scheduler.running)
            places = max(0, places + len(decoders))
            selected = set(sorted(decoders + waiting, key=priority)[:places])
            victims = [req for req in decoders if req not in selected]
            for victim in victims:
                scheduler.running.remove(victim)
                scheduler._preempt_request(victim, time.monotonic())
            self.policy_preemptions += len(victims)
            waiting = sorted(waiting + victims, key=priority)

        scheduler.waiting.remove_requests(waiting)
        for request in waiting:
            scheduler.waiting.add_request(request)

    def batch_cap(self, requests: list["Request"]) -> int:
        if any(request.num_output_tokens < 2 for request in requests):
            return 1
        if not self.is_adaptive:
            return self.cap
        if self.oracle:
            remaining = [
                len(request.sampling_params.trace_decode_token_ids) - request.num_output_tokens
                for request in requests
            ]
        else:
            remaining = [
                request.predicted_total_output_tokens - request.num_output_tokens
                for request in requests
                if request.predicted_total_output_tokens is not None
            ]
        if self.batch_statistic is not None:
            positive = sorted(value for value in remaining if value > 0)
            if not positive:
                return UNKNOWN_REMAINING_CAP
            if self.batch_statistic == "minimum":
                return positive[0]
            if len(positive) == 1:
                return positive[0]
            index, remainder = divmod(len(positive) - 1, 10)
            return (positive[index] * (10 - remainder) + positive[index + 1] * remainder) // 10
        if len(remaining) != len(requests):
            return 1
        assert self.thresholds is not None
        return 1 << sum(min(remaining) >= threshold for threshold in self.thresholds)

    def record_predictions(
        self, scheduler: "Scheduler", model_output: "ModelRunnerOutput"
    ) -> None:
        if not self.is_adaptive or self.oracle:
            return
        for req_id, value in model_output.predicted_total_output_tokens.items():
            request = scheduler.requests.get(req_id)
            if (
                request is not None
                and request.predicted_total_output_tokens is None
                and math.isfinite(value)
            ):
                output_cap = request.max_tokens
                if request.sampling_params.trace_decode_token_ids is not None:
                    # max_tokens is the true trace length during replay.
                    output_cap = min(2048, scheduler.max_model_len - request.num_prompt_tokens)
                request.predicted_total_output_tokens = min(output_cap, max(1, math.ceil(value)))
                self.predictions_collected += 1

    def prepare(
        self, scheduler: "Scheduler", scheduled: "SchedulerOutput"
    ) -> DecodeStepGroup | None:
        cached = scheduled.scheduled_cached_reqs
        if (
            not cached.req_ids
            or scheduled.scheduled_new_reqs
            or scheduled.scheduled_encoder_inputs
            or scheduled.scheduled_spec_decode_tokens
            or set(cached.req_ids) != scheduled.num_scheduled_tokens.keys()
            or scheduled.total_num_scheduled_tokens != len(cached.req_ids)
        ):
            return None

        requests = [scheduler.requests[req_id] for req_id in cached.req_ids]
        eos = {}
        limits = {}
        trace_offsets = {}
        for request, before in zip(requests, cached.num_computed_tokens, strict=True):
            params = request.sampling_params
            if (
                params is None
                or request.resumable
                or request.num_output_tokens == 0
                or before != request.num_tokens - 1
                or params.temperature != 0
                or params.stop
                or params.stop_token_ids
                or params.min_tokens
                or params.repetition_detection
                or params.logprobs is not None
                or params.prompt_logprobs is not None
                or params.logprob_token_ids is not None
                or params.prompt_logprob_token_ids is not None
                or params.logit_bias
                or params.bad_words
                or params.allowed_token_ids is not None
                or params.structured_outputs is not None
                or params.presence_penalty != 0
                or params.frequency_penalty != 0
                or params.repetition_penalty != 1
            ):
                return None
            req_id = request.request_id
            if params.trace_decode_token_ids is not None:
                trace_offsets[req_id] = request.num_output_tokens
            eos[req_id] = -1 if params.eos_token_id is None else params.eos_token_id
            limits[req_id] = min(
                request.max_tokens - request.num_output_tokens,
                scheduler.max_model_len - request.num_tokens,
            )
        if (trace_offsets or self.oracle) and len(trace_offsets) != len(requests):
            return None
        limit = min(limits.values())
        if limit <= 0:
            return None
        requested_cap = limit if self.eos_only else min(self.batch_cap(requests), limit)
        cap = requested_cap
        extended = self.uses_extended_reservation
        if cap > 1:
            cap = self.reserve(scheduler, scheduled, requests, cap, use_available=extended)
        return DecodeStepGroup(
            cap, eos, limits,
            kv_boundary=extended and cap < requested_cap,
            trace_offsets=trace_offsets or None,
        )

    @staticmethod
    def reserve(scheduler, scheduled, requests, cap, *, use_available: bool) -> int:
        cache = scheduler.kv_cache_manager
        block_size = cache.coordinator.single_type_managers[0].block_size
        existing = [len(cache.get_block_ids(req.request_id)[0]) for req in requests]
        available = cache.block_pool.get_num_free_blocks()

        def extra_blocks(steps: int) -> list[int]:
            return [
                max(0, (req.num_computed_tokens + steps - 2) // block_size + 1 - have)
                for req, have in zip(requests, existing, strict=True)
            ]

        required = extra_blocks(cap)
        if sum(required) > available:
            if not use_available:
                return 1
            # The device can continue until it would need an unreserved KV page.
            low, high = 1, cap - 1
            while low < high:
                middle = (low + high + 1) // 2
                if sum(extra_blocks(middle)) <= available:
                    low = middle
                else:
                    high = middle - 1
            cap = low
            required = extra_blocks(cap)

        cached = scheduled.scheduled_cached_reqs
        for index, request in enumerate(requests):
            if not required[index]:
                continue
            new_blocks = cache.allocate_slots(
                request, num_new_tokens=cap - 1, delay_cache_blocks=True
            )
            if new_blocks is None:
                # Previously appended blocks remain assigned to their requests.
                return 1
            extra_ids = new_blocks.get_block_ids(allow_none=True)
            if extra_ids is not None:
                current = cached.new_block_ids[index]
                cached.new_block_ids[index] = (
                    extra_ids if current is None else (current[0] + extra_ids[0],)
                )
        return cap

    def release_unused_kv(self, scheduler: "Scheduler", req_ids: list[str]) -> None:
        if not self.uses_extended_reservation:
            return
        cache = scheduler.kv_cache_manager
        manager = cache.coordinator.single_type_managers[0]
        for req_id in req_ids:
            req = scheduler.requests.get(req_id)
            if req is None or req.is_finished():
                continue
            blocks = manager.req_to_blocks[req_id]
            used = math.ceil(req.num_computed_tokens / manager.block_size)
            if used < len(blocks):
                assert manager.num_cached_block.get(req_id, 0) <= used
                cache.block_pool.free_blocks(reversed(blocks[used:]))
                del blocks[used:]
                self.shortened_tables.add(req_id)

    def refresh_block_tables(
        self, scheduler: "Scheduler", scheduled: "SchedulerOutput"
    ) -> None:
        if not self.shortened_tables:
            return
        cached = scheduled.scheduled_cached_reqs
        self.shortened_tables.intersection_update(scheduler.requests)
        self.shortened_tables.difference_update(
            req.req_id for req in scheduled.scheduled_new_reqs
        )
        for index, req_id in enumerate(cached.req_ids):
            if req_id in self.shortened_tables:
                cached.new_block_ids[index] = scheduler.kv_cache_manager.get_block_ids(req_id)
                scheduled.decode_block_table_resets.add(req_id)
        self.shortened_tables.difference_update(scheduled.decode_block_table_resets)
