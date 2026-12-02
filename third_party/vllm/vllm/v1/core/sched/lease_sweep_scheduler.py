# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed FCFS, whole-response SJF, and adaptive decode lease experiments."""

import time

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.length_aware_scheduler import LengthAwareScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import RequestStatus


def adaptive_lease_steps(remaining, statistic, cap, fallback):
    ordered = sorted(remaining)
    if not ordered or ordered[0] <= 0:
        steps = fallback
    elif statistic == "minimum":
        steps = ordered[0]
    else:
        index, remainder = divmod(len(ordered) - 1, 10)
        right = min(index + 1, len(ordered) - 1)
        steps = (ordered[index] * (10 - remainder) + ordered[right] * remainder) // 10
    return min(steps, cap) if cap is not None else steps


class LeaseSweepScheduler(LengthAwareScheduler):
    """Apply the experimental lease rules around the normal vLLM step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        settings = self.vllm_config.additional_config["lease_sweep"]
        self.mode = settings["mode"]
        self.replacement = settings.get("replacement", "fcfs")
        self.statistic = settings.get("statistic", "minimum")
        self.cap = settings.get("cap")
        self.fallback = settings.get("fallback", 1)
        if self.mode not in {"fixed", "whole", "adaptive"}:
            raise ValueError("Invalid lease sweep mode")
        if self.replacement not in {"fcfs", "sjf", "hrrn"}:
            raise ValueError("Invalid lease replacement policy")
        if self.statistic not in {"minimum", "p10"}:
            raise ValueError("Invalid lease statistic")
        if self.fallback not in {1, 8} or self.cap not in {8, 32, None}:
            raise ValueError("Invalid adaptive lease cap or fallback")
        if self.length_prediction_config.predictor_disabled != (self.mode == "fixed"):
            raise ValueError("Only fixed FCFS disables the predictor")
        self.batch_steps_left: int | None = None
        self.protected = set()
        if self.mode == "whole":
            groups = self.kv_cache_config.kv_cache_groups
            if len(groups) != 1 or not issubclass(
                groups[0].manager_cls, FullAttentionManager
            ):
                raise ValueError("Whole-response leases require one full-attention KV group")
            self.lease_block_size = groups[0].block_size
        self.track_wait_time = self.replacement == "hrrn"

    @staticmethod
    def _is_decode(request):
        return (
            request.num_output_tokens > 0
            and request.num_computed_tokens >= request.num_tokens - 1
        )

    @staticmethod
    def _remaining(request):
        total = request.predicted_total_output_tokens
        total = request.max_tokens if total is None else total
        return total - request.num_output_tokens

    def _replace(self, eligible, now_ns):
        waiting = [
            request for request in self.waiting
            if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        ]
        open_slots = self.max_num_active_reqs - len(self.running)
        replacements = min(len(eligible), max(0, len(waiting) - open_slots))
        if replacements == 0:
            return

        if self.replacement == "fcfs":
            victims = eligible[:replacements]
        else:
            waiting_set = set(waiting)

            def priority(request):
                remaining = max(1, self._remaining(request))
                score = remaining
                if self.replacement == "hrrn":
                    last_served_ns = self.unscheduled_since_ns[request.request_id]
                    wait_ns = now_ns - last_served_ns if request in waiting_set else 0
                    score = -wait_ns / remaining
                return score, request.arrival_time, request.request_id

            probe = next(
                (req for req in waiting if req.predicted_total_output_tokens is None),
                None,
            )
            ranked = sorted(
                eligible + [req for req in waiting if req is not probe], key=priority
            )
            winners = ([probe] if probe is not None else []) + ranked
            selected = winners[:len(eligible) + open_slots]
            selected_set = set(selected)
            victims = [req for req in eligible if req not in selected_set]
            self.waiting.remove_requests(waiting)
            for req in [req for req in selected if req not in eligible] + [
                req for req in waiting if req not in selected_set
            ]:
                self.waiting.add_request(req)

        timestamp = time.monotonic()
        for victim in victims:
            self.running.remove(victim)
            self._preempt_request(victim, timestamp)
            self.waiting.remove_request(victim)
            self.waiting.add_request(victim)

    def _whole_blocks(self, request):
        context = min(self.max_model_len, request.num_prompt_tokens + request.max_tokens)
        return (context + self.lease_block_size - 1) // self.lease_block_size

    def _prompt_blocks(self, request):
        return (request.num_prompt_tokens + self.lease_block_size - 1) // self.lease_block_size

    def _reserved_blocks(self):
        return sum(
            self._whole_blocks(req) if req.request_id in self.protected
            else self._prompt_blocks(req)
            for req in self.running
        )

    def _choose_whole_decodes(self):
        staged = sorted(
            (
                req for req in self.running
                if self._is_decode(req) and req.request_id not in self.protected
            ),
            key=lambda req: (self._remaining(req), req.arrival_time, req.request_id),
        )
        free_blocks = self.cache_config.num_gpu_blocks - 1 - self._reserved_blocks()
        for req in staged:
            extra = self._whole_blocks(req) - self._prompt_blocks(req)
            if extra <= free_blocks:
                self.protected.add(req.request_id)
                free_blocks -= extra
                req.next_decode_eligible_step = 0
            else:
                req.next_decode_eligible_step = self.current_step + 2

    def _next_waiting_queue(self, take_async_kv):
        queue = super()._next_waiting_queue(take_async_kv)
        if self.mode != "whole" or not queue:
            return queue
        candidate = queue.peek_request()
        unprotected = [
            req for req in self.running if req.request_id not in self.protected
        ]
        unprotected.append(candidate)
        headroom = max(
            self._whole_blocks(req) - self._prompt_blocks(req) for req in unprotected
        )
        required = self._reserved_blocks() + self._prompt_blocks(candidate) + headroom
        if required >= self.cache_config.num_gpu_blocks:
            if not self.running:
                raise RuntimeError(
                    "One whole response cannot fit in the available KV cache"
                )
            return FCFSRequestQueue()
        return queue

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        if self.mode == "whole":
            raise RuntimeError("Whole-response lease would require KV preemption")
        super()._preempt_request(request, timestamp, drop_stale_output)

    def _free_request(self, request, delay_free_blocks=False):
        self.protected.discard(request.request_id)
        return super()._free_request(request, delay_free_blocks)

    def schedule(self, throttle_prefills=False):
        ready = [req for req in self.running if self._is_decode(req)]
        if self.pause_state == PauseState.UNPAUSED:
            if self.mode == "fixed":
                expired = [
                    req for req in ready if req.lease_decode_steps >= self.lease_iterations
                ]
                self._replace(expired, 0)
                for req in expired:
                    req.lease_decode_steps = 0
            elif self.mode == "whole":
                self._choose_whole_decodes()
            else:
                if not ready:
                    self.batch_steps_left = None
                if self.batch_steps_left == 0:
                    self._replace(ready, time.monotonic_ns())
                    self.batch_steps_left = None
        ready = [req for req in self.running if self._is_decode(req)]
        output = Scheduler.schedule(self, throttle_prefills)
        scheduled = [req for req in ready if req.request_id in output.num_scheduled_tokens]
        self._lease_decode_ids = {req.request_id for req in scheduled}
        self._count_lease_steps(output, self._lease_decode_ids, self.requests)
        if self.mode == "adaptive" and self.batch_steps_left is None and scheduled:
            self.batch_steps_left = adaptive_lease_steps(
                [self._remaining(req) for req in scheduled],
                self.statistic,
                self.cap,
                self.fallback,
            )
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if self.mode == "adaptive" and self.batch_steps_left:
            if any(
                tokens and req_id in self._lease_decode_ids
                for req_id, tokens in zip(
                    model_runner_output.req_ids, model_runner_output.sampled_token_ids
                )
            ):
                self.batch_steps_left -= 1
        return super().update_from_output(scheduler_output, model_runner_output)
