# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-admission and SJF schedulers for fixed-token serving replays."""

import json
import math
from pathlib import Path

from vllm.v1.core.sched.length_aware_scheduler import LengthAwareScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

MEASURED_REQUEST_PREFIX = "kv-measured-"
ARMS = ("stock", "fixed-32", "fixed-64", "mlp", "oracle")
SJF_ARMS = ("sjf-prefix", "sjf-decode", "sjf-sum")
HORIZON = 64
PREDICTION_MARGIN = 16


class ReplayMetrics:
    """Collect counters for matched serving replays."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = self.vllm_config.additional_config["kv_admission_replay"]
        self.arm = config["arm"]
        self.summary_path = Path(config["summary_path"])
        self.measured_requests = config["measured_requests"]
        managers = self.kv_cache_manager.coordinator.single_type_managers
        if (
            self.arm not in self.supported_arms
            or len(managers) != 1
            or not isinstance(managers[0], FullAttentionManager)
            or self.scheduler_config.async_scheduling
            or self.vllm_config.speculative_config is not None
            or self.vllm_config.max_concurrent_batches != 1
            or self.connector is not None
            or self.ec_connector is not None
        ):
            raise ValueError("KV replay requires synchronous, single-group full attention")
        self.kv_manager = managers[0]
        self.high_water: dict[str, int] = {}
        self.preemptions = 0
        self.recomputed_tokens = 0
        self.completed = 0
        self.predictions = 0
        self.reserve_checks = 0
        self.reserved_blocks = 0

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills)
        self.preemptions += sum(
            rid.startswith(MEASURED_REQUEST_PREFIX) for rid in output.preempted_req_ids or ()
        )
        cached = output.scheduled_cached_reqs
        starts = zip(cached.req_ids, cached.num_computed_tokens, strict=True)
        pending = [(req.req_id, req.num_computed_tokens) for req in output.scheduled_new_reqs]
        for req_id, start in [*starts, *pending]:
            if not req_id.startswith(MEASURED_REQUEST_PREFIX):
                continue
            stop = start + output.num_scheduled_tokens.get(req_id, 0)
            old_end = self.high_water.get(req_id, 0)
            self.recomputed_tokens += max(0, min(stop, old_end) - start)
            self.high_water[req_id] = max(stop, old_end)
        return output

    def _free_request(self, request, delay_free_blocks=False):
        result = super()._free_request(request, delay_free_blocks)
        if request.request_id.startswith(MEASURED_REQUEST_PREFIX):
            self.high_water.pop(request.request_id, None)
            self.completed += 1
            if self.completed == self.measured_requests:
                self.summary_path.write_text(json.dumps({
                    "actual_kv_blocks": self.kv_cache_config.num_blocks,
                    "kv_block_size": self.kv_manager.block_size,
                    "preemptions": self.preemptions,
                    "recomputed_kv_tokens": self.recomputed_tokens,
                    "mlp_predictions": self.predictions,
                    "reserve_checks": self.reserve_checks,
                    "mean_reserved_blocks": (
                        self.reserved_blocks / self.reserve_checks
                        if self.reserve_checks else 0
                    ),
                }))
        return result


class KVAdmissionScheduler(ReplayMetrics, Scheduler):
    """Reserve room for active decode growth when admitting FCFS work."""

    supported_arms = ARMS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizon = 32 if self.arm == "fixed-32" else HORIZON

    def _growth_tokens(self, request):
        emitted = request.num_output_tokens
        if self.arm == "oracle" and emitted:
            remaining = len(request.sampling_params.trace_decode_token_ids) - emitted
            return max(0, min(self.horizon, remaining))
        estimate = request.predicted_total_output_tokens
        if self.arm == "mlp" and estimate is not None:
            remaining = estimate - emitted
            if remaining > 0:
                return min(self.horizon, remaining + PREDICTION_MARGIN)
        return self.horizon

    def _blocks_at(self, tokens):
        return math.ceil(min(tokens, self.max_model_len) / self.kv_manager.block_size)

    def _decode_kv_admission_reserve(self, request):
        if self.arm == "stock" or not self.running:
            return 0
        # The allocator charges the candidate's actual prompt allocation itself.
        needed = self._blocks_at(request.num_tokens + self._growth_tokens(request))
        reserve = needed - self._blocks_at(request.num_tokens)
        for active in self.running:
            allocated = len(self.kv_manager.req_to_blocks[active.request_id])
            needed = self._blocks_at(active.num_tokens + self._growth_tokens(active))
            reserve += max(0, needed - allocated)
        if request.request_id.startswith(MEASURED_REQUEST_PREFIX):
            self.reserve_checks += 1
            self.reserved_blocks += reserve
        return reserve

    def update_from_output(self, scheduler_output, model_runner_output):
        if self.arm == "mlp":
            for req_id, value in model_runner_output.predicted_total_output_tokens.items():
                request = self.requests.get(req_id)
                if request is not None and request.predicted_total_output_tokens is None:
                    if math.isfinite(value):
                        request.predicted_total_output_tokens = max(1, math.ceil(value))
                        self.predictions += req_id.startswith(MEASURED_REQUEST_PREFIX)
        return super().update_from_output(scheduler_output, model_runner_output)


class SJFScoreReplayScheduler(ReplayMetrics, LengthAwareScheduler):
    """Compare score definitions under the same fixed decode lease."""

    supported_arms = SJF_ARMS

    def _score(self, request, now_ns):
        prompt = request.num_prompt_tokens
        if self.arm == "sjf-prefix":
            score = prompt
        else:
            # Replay normalizes request.max_tokens to the true trace length.
            # Rank using the raw prediction and the common serving budget.
            output_cap = min(2048, self.max_model_len - prompt)
            raw = self.raw_predictions.get(request.request_id)
            total = output_cap if raw is None or not math.isfinite(raw) else math.ceil(raw)
            remaining = max(1, min(total, output_cap) - request.num_output_tokens)
            score = prompt + remaining if self.arm == "sjf-sum" else remaining
        return score, request.arrival_time, request.request_id

    def update_from_output(self, scheduler_output, model_runner_output):
        for req_id, value in model_runner_output.predicted_total_output_tokens.items():
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.predicted_total_output_tokens is None
                and req_id.startswith(MEASURED_REQUEST_PREFIX)
                and math.isfinite(value)
            ):
                self.predictions += 1
        return super().update_from_output(scheduler_output, model_runner_output)
