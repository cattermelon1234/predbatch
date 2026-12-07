# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Length-aware decode service leases with optional priority bonuses."""

import json
import math
import random
import time

from vllm.length_aware.oracle import (
    load_oracle_lengths,
    predict_oracle_length,
    prompt_token_key,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.length_predictor import LengthPredictorConfig


class LengthAwareScheduler(Scheduler):
    """Protect admitted decodes for K steps, then prefer shorter work."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = LengthPredictorConfig.from_vllm_config(self.vllm_config)
        if config is None:
            raise ValueError(
                "LengthAwareScheduler requires length_aware_scheduler config"
            )
        if self.scheduler_config.async_scheduling and not isinstance(
            self, AsyncScheduler
        ):
            raise ValueError(
                "Async scheduling needs output placeholders; use "
                "AsyncLengthAwareScheduler or pass --no-async-scheduling"
            )
        self.lease_iterations = config.lease_iterations
        self.preemption_cutoff = config.preemption_cutoff
        self.overrun_growth = config.overrun_growth
        # Refreshed totals for requests that outran their prediction; the
        # original prediction stays on the request for accuracy reports.
        self.refreshed_totals: dict[str, int] = {}
        self.starvation_interval_ns = config.starvation_interval_ms * 1_000_000
        self.early_token_bonus = config.early_token_bonus
        self.track_wait_time = bool(self.starvation_interval_ns)
        self.unscheduled_since_ns: dict[str, int] = {}
        self.length_prediction_config = config
        self.oracle_lengths = (
            load_oracle_lengths(config.oracle_length_file)
            if config.oracle_length_file is not None
            else None
        )
        self.raw_predictions: dict[str, float] = {}
        # Shuffle control: earlier MLP predictions, drawn from in place of each
        # request's own, so the policy keeps the MLP's length distribution but
        # loses its per-request information.
        self.prediction_pool: list[float] = []
        self.shuffle_rng = random.Random(config.shuffle_seed)
        self.prediction_log = (
            open(config.prediction_log_file, "a", buffering=1)  # noqa: SIM115
            if config.prediction_log_file is not None
            else None
        )

    def _oracle_estimate(self, request: Request) -> int:
        extra = request.sampling_params.extra_args if request.sampling_params else None
        extra = extra or {}
        if self.oracle_lengths is not None:
            if request.prompt_token_ids is None:
                raise ValueError("Oracle replay requires prompt token IDs")
            key = prompt_token_key(request.prompt_token_ids)
            if key not in self.oracle_lengths:
                raise ValueError(
                    "Prompt missing from oracle lookup; check dataset and tokenizer"
                )
            length = self.oracle_lengths[key]
        else:
            length = extra.get("length_aware_oracle_length")
            key = extra.get("length_aware_oracle_key")
        if type(length) is not int or not 0 < length <= request.max_tokens:
            raise ValueError(
                "Oracle requests require length_aware_oracle_length in [1, max_tokens]"
            )
        if not isinstance(key, str):
            raise ValueError("Oracle requests require a stable length_aware_oracle_key")
        config = self.length_prediction_config
        assert config.oracle_accuracy is not None
        return predict_oracle_length(
            length, key, config.oracle_accuracy, config.oracle_seed
        )

    def _shuffled(self, value: float) -> float:
        """A uniformly drawn earlier prediction; the first request keeps its own."""
        pool = self.prediction_pool
        drawn = self.shuffle_rng.choice(pool) if pool else value
        if math.isfinite(value):
            self.prediction_pool.append(value)
        return drawn

    @staticmethod
    def _emitted(request: Request) -> int:
        """Output tokens sampled or in flight; placeholders are 0 without async."""
        return request.num_output_tokens + request.num_output_placeholders

    def _is_lease_decode(self, request: Request) -> bool:
        return (
            request.num_computed_tokens >= request.num_prompt_tokens
            and self._emitted(request) > 0
        )

    @staticmethod
    def _count_lease_steps(output: SchedulerOutput, decode_ids: set[str], requests):
        """Charge a lease step when a decode is scheduled, not when it returns.

        Async scheduling plans step n+1 before step n's output is processed, so
        counting here keeps one counter per request without pairing steps to
        outputs. A granted step cannot be revoked, so it counts toward the lease.
        """
        for req_id in decode_ids.intersection(output.num_scheduled_tokens):
            requests[req_id].lease_decode_steps += 1

    def _total_estimate(self, request: Request) -> int | None:
        """Predicted total output, grown geometrically each time output reaches it.

        Without `overrun_growth`, a request past its prediction scores as one
        token from done and is never preempted, however long it actually runs.
        """
        predicted = request.predicted_total_output_tokens
        if predicted is None or self.overrun_growth is None:
            return predicted
        estimate = self.refreshed_totals.get(request.request_id, predicted)
        emitted = self._emitted(request)
        while estimate <= emitted and estimate < request.max_tokens:
            estimate = min(
                request.max_tokens, math.ceil(estimate * self.overrun_growth)
            )
        if estimate != predicted:
            self.refreshed_totals[request.request_id] = estimate
        return estimate

    def _preemptible(self, request: Request) -> bool:
        """Only requests early in their predicted reply may lose their slot.

        Late preemption discards the most KV cache for the least scheduling gain.
        """
        if self.preemption_cutoff is None:
            return True
        total = self._total_estimate(request)
        return total is None or self._emitted(request) < self.preemption_cutoff * total

    def _score(self, request: Request, now_ns: int) -> tuple[int, float, str]:
        total = self._total_estimate(request)
        score = max(1, (total or request.max_tokens) - self._emitted(request))
        if self.starvation_interval_ns:
            unscheduled_since_ns = self.unscheduled_since_ns[request.request_id]
            score -= (now_ns - unscheduled_since_ns) // self.starvation_interval_ns
        if self._emitted(request) < 2:
            score -= self.early_token_bonus
        return score, request.arrival_time, request.request_id

    def add_request(self, request: Request) -> None:
        if request.resumable or request.mm_features or request.lora_request:
            raise ValueError("Length-aware scheduling requires plain text requests")
        if self.length_prediction_config.oracle_accuracy is not None:
            estimate = self._oracle_estimate(request)
            if self.length_prediction_config.oracle_timing == "arrival":
                request.predicted_total_output_tokens = estimate
        super().add_request(request)
        if self.track_wait_time:
            self.unscheduled_since_ns[request.request_id] = time.monotonic_ns()

    def _free_request(self, request: Request, delay_free_blocks: bool = False):
        self.unscheduled_since_ns.pop(request.request_id, None)
        refreshed = self.refreshed_totals.pop(request.request_id, None)
        raw = self.raw_predictions.pop(request.request_id, None)
        if self.prediction_log is not None and request.prompt_token_ids is not None:
            reason = request.get_finished_reason()
            record = {
                "prompt_key": prompt_token_key(request.prompt_token_ids),
                "prompt_tokens": request.num_prompt_tokens,
                "raw_prediction": raw,
                "predicted": request.predicted_total_output_tokens,
                "refreshed_total": refreshed,
                "output_tokens": request.num_output_tokens,
                "preemptions": request.num_preemptions,
                "finish_reason": str(reason) if reason is not None else None,
            }
            self.prediction_log.write(json.dumps(record) + "\n")
        return super()._free_request(request, delay_free_blocks)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        request.lease_decode_steps = 0
        super()._preempt_request(request, timestamp, drop_stale_output)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        now_ns = time.monotonic_ns() if self.starvation_interval_ns else 0
        if self.pause_state == PauseState.UNPAUSED:
            self._reconsider_membership(now_ns)
        # The base FCFS allocator evicts from the tail under memory pressure.
        self.running.sort(
            key=lambda r: (
                r.lease_decode_steps >= self.lease_iterations and self._preemptible(r),
                self._score(r, now_ns),
            )
        )
        decode_ids = {r.request_id for r in self.running if self._is_lease_decode(r)}
        output = super().schedule(throttle_prefills)
        self._count_lease_steps(output, decode_ids, self.requests)
        return output

    def _reconsider_membership(self, now_ns: int) -> None:
        expired = [
            r for r in self.running if r.lease_decode_steps >= self.lease_iterations
        ]
        victims = [r for r in expired if self._preemptible(r)]
        candidates = [
            r
            for r in self.waiting
            if r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        ]
        unseen = [r for r in candidates if r.predicted_total_output_tokens is None]
        probe = min(unseen, key=lambda r: r.arrival_time) if unseen else None
        known = sorted(
            (r for r in candidates if r.predicted_total_output_tokens is not None),
            key=lambda r: self._score(r, now_ns),
        )
        full = len(self.running) >= min(
            self.max_num_active_reqs, self.max_num_running_reqs
        )
        selected = []
        for candidate in ([probe] if probe is not None else []) + known:
            if not full:
                break
            if not victims:
                break
            victim = max(victims, key=lambda r: self._score(r, now_ns))
            if (
                candidate is not probe
                and self._score(candidate, now_ns)[0] >= self._score(victim, now_ns)[0]
            ):
                continue
            self.running.remove(victim)
            expired.remove(victim)
            victims.remove(victim)
            self._preempt_request(victim, time.monotonic())
            selected.append(candidate)
        for request in expired:
            request.lease_decode_steps = 0
        # Rebuild through the queue interface; preemption prepends victims.
        waiting = list(self.waiting)
        self.waiting.remove_requests(waiting)
        selected_ids = {r.request_id for r in selected}
        remaining = [r for r in waiting if r.request_id not in selected_ids]
        remaining.sort(
            key=lambda r: (
                r.predicted_total_output_tokens is not None,
                (0, r.arrival_time, r.request_id)
                if r.predicted_total_output_tokens is None
                else self._score(r, now_ns),
            )
        )
        for request in selected + remaining:
            self.waiting.add_request(request)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        for req_id, value in model_runner_output.predicted_total_output_tokens.items():
            request = self.requests.get(req_id)
            if request is not None and request.predicted_total_output_tokens is None:
                self.raw_predictions[req_id] = value
                if self.length_prediction_config.shuffle_predictions:
                    value = self._shuffled(value)
                request.predicted_total_output_tokens = (
                    min(request.max_tokens, max(1, math.ceil(value)))
                    if math.isfinite(value)
                    else request.max_tokens
                )
        for req_id, tokens in zip(
            model_runner_output.req_ids, model_runner_output.sampled_token_ids
        ):
            request = self.requests.get(req_id)
            if (
                request is not None
                and tokens
                and request.predicted_total_output_tokens is None
                and self.length_prediction_config.oracle_accuracy is not None
            ):
                request.predicted_total_output_tokens = self._oracle_estimate(request)
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self.track_wait_time:
            now_ns = time.monotonic_ns()
            for request_id in scheduler_output.num_scheduled_tokens:
                if request_id in self.unscheduled_since_ns:
                    self.unscheduled_since_ns[request_id] = now_ns
        return outputs


class AsyncLengthAwareScheduler(LengthAwareScheduler, AsyncScheduler):
    """Lease scheduling with host scheduling overlapped with GPU execution.

    Method order runs the lease logic, then AsyncScheduler's output-placeholder
    bookkeeping, then the base Scheduler. Predictions and wait-time resets arrive
    one step after the step that produced them.
    """
