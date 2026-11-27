"""A discrete-event, shared-batch simulator. No model inference and no sleeps."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from predbatch.cache import KVCache, prefix_keys
from predbatch.policies import Policy, PredictionTable
from predbatch.schema import Arrival, Prompt
from predbatch.timing import BatchTimer, BatchWork, TimingConfig


@dataclass(frozen=True)
class SimulationConfig:
    policy: str = "fcfs"
    max_batched_tokens: int = 512
    max_sequences: int = 32
    max_running: int = 32
    prefill_chunk_size: int = 256
    kv_blocks: int = 4096
    block_size: int = 16
    prefix_caching: bool = True
    aging_s: float = 0.0
    max_wait_s: float = 0.0
    seed: int = 42
    stop_at_s: float | None = None
    measurement_start_s: float = 0.0
    measurement_end_s: float | None = None
    ttft_slo_s: float = 1.0
    tpot_slo_s: float = 0.1
    e2e_slo_s: float | None = None
    check_invariants: bool = False
    max_iterations: int = 10_000_000

    def __post_init__(self) -> None:
        for name in (
            "max_batched_tokens",
            "max_sequences",
            "max_running",
            "prefill_chunk_size",
            "kv_blocks",
            "block_size",
            "max_iterations",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("aging_s", "max_wait_s", "measurement_start_s", "ttft_slo_s", "tpot_slo_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("stop_at_s", "measurement_end_s", "e2e_slo_s"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if (
            self.measurement_end_s is not None
            and self.measurement_end_s <= self.measurement_start_s
        ):
            raise ValueError("measurement end must follow measurement start")


@dataclass(eq=False)
class RequestState:
    arrival: Arrival
    prompt: Prompt
    order: int
    keys: list[str]
    computed: int = 0
    emitted: int = 0
    recover_to: int = 0
    running: bool = False
    first_scheduled_s: float | None = None
    last_service_s: float | None = None
    finish_s: float | None = None
    token_times: list[float] = field(default_factory=list)
    preemptions: int = 0
    cached_tokens: int = 0
    recomputed_tokens: int = 0
    last_prediction_position: int = -1

    @property
    def next_context(self) -> int:
        return len(self.prompt.prompt_token_ids) + self.emitted

    @property
    def is_decode(self) -> bool:
        return self.emitted > 0 and self.computed == self.next_context - 1

    def result(self) -> dict:
        arrival = self.arrival.arrival_time_s
        ttft = self.token_times[0] - arrival if self.token_times else None
        e2e = self.finish_s - arrival if self.finish_s is not None else None
        tpot = (
            (self.token_times[-1] - self.token_times[0]) / (self.emitted - 1)
            if self.finish_s is not None and self.emitted > 1
            else None
        )
        return {
            "request_id": self.arrival.request_id,
            "prompt_id": self.prompt.prompt_id,
            "arrival_time_s": arrival,
            "input_length": len(self.prompt.prompt_token_ids),
            "output_length": self.prompt.output_length,
            "output_length_source": self.prompt.output_length_source,
            "emitted_tokens": self.emitted,
            "first_scheduled_s": self.first_scheduled_s,
            "first_token_s": self.token_times[0] if self.token_times else None,
            "finish_s": self.finish_s,
            "queue_time_s": self.first_scheduled_s - arrival
            if self.first_scheduled_s is not None
            else None,
            "ttft_s": ttft,
            "e2e_s": e2e,
            "tpot_s": tpot,
            "inter_token_s": [
                b - a for a, b in zip(self.token_times, self.token_times[1:], strict=False)
            ],
            "cached_tokens": self.cached_tokens,
            "preemptions": self.preemptions,
            "recomputed_tokens": self.recomputed_tokens,
            "status": "completed" if self.finish_s is not None else "unfinished",
        }


@dataclass
class SimulationResult:
    requests: list[dict]
    counters: dict
    config: dict
    timing: dict


class Simulator:
    def __init__(
        self,
        prompts: Callable[[str], Prompt],
        arrivals: list[Arrival],
        config: SimulationConfig | None = None,
        timing: TimingConfig | None = None,
        predictions: PredictionTable | None = None,
        event_sink: Callable[[dict], None] | None = None,
    ):
        config = config or SimulationConfig()
        timing = timing or TimingConfig()
        self.config = config
        self.timing_config = timing
        self.timer = BatchTimer(timing, config.seed)
        self.cache = KVCache(config.kv_blocks, config.block_size, config.prefix_caching)
        self.predictions = predictions or PredictionTable()
        self.policy = Policy(config.policy, self.predictions, config.aging_s, config.max_wait_s)
        self.event_sink = event_sink
        self.states = []
        self.now = 0.0
        self.pending = 0
        self.waiting: list[RequestState] = []
        self.active: list[RequestState] = []
        self.iterations = 0
        self.prefill_tokens = 0
        self.decode_tokens = 0
        self.prediction_updates = 0
        self.peak_waiting = 0
        self.peak_running = 0
        self.scheduling_wall_s = 0.0
        self.output_in_window = 0
        if len({a.request_id for a in arrivals}) != len(arrivals):
            raise ValueError("request IDs must be unique")
        if not arrivals:
            raise ValueError("arrival trace is empty")
        loaded = {}
        for order, arrival in enumerate(
            sorted(arrivals, key=lambda a: (a.arrival_time_s, a.request_id))
        ):
            if arrival.prompt_id not in loaded:
                prompt = prompts(arrival.prompt_id)
                total_context = len(prompt.prompt_token_ids) + prompt.output_length - 1
                if math.ceil(total_context / config.block_size) > config.kv_blocks:
                    raise ValueError(
                        f"request {arrival.request_id} cannot fit alone in the KV cache"
                    )
                keys = prefix_keys(
                    prompt.prompt_token_ids + prompt.output_token_ids, config.block_size
                )
                loaded[arrival.prompt_id] = (prompt, keys)
            prompt, keys = loaded[arrival.prompt_id]
            self.states.append(RequestState(arrival, prompt, order, keys))

    def _event(self, kind: str, **fields) -> None:
        if self.event_sink:
            self.event_sink({"event": kind, "time_s": self.now, **fields})

    def _enqueue(self) -> None:
        while self.pending < len(self.states):
            request = self.states[self.pending]
            if request.arrival.arrival_time_s > self.now:
                break
            self.waiting.append(request)
            self.pending += 1
            self._event(
                "arrival",
                request_id=request.arrival.request_id,
                arrival_time_s=request.arrival.arrival_time_s,
            )
        self.peak_waiting = max(self.peak_waiting, len(self.waiting))

    def _admit(self) -> None:
        self.waiting.sort(key=lambda r: self.policy.key(r, self.now))
        slots = self.config.max_running - len(self.active)
        admitted, self.waiting = self.waiting[:slots], self.waiting[slots:]
        for request in admitted:
            request.running = True
            # At least the last context token must be computed to obtain logits.
            hits = self.cache.attach(
                request.arrival.request_id, request.keys, request.next_context - 1
            )
            request.computed = hits
            request.cached_tokens += hits
            self.active.append(request)
            self._event("admit", request_id=request.arrival.request_id, cached_tokens=hits)
        self.peak_running = max(self.peak_running, len(self.active))

    def _preempt(self, request: RequestState) -> None:
        self.cache.release(request.arrival.request_id)
        request.recover_to = max(request.recover_to, request.computed)
        request.computed = 0
        request.running = False
        request.preemptions += 1
        self.active.remove(request)
        self.waiting.append(request)
        self._event("preempt", request_id=request.arrival.request_id)

    def _reserve(self, request: RequestState, target: int, protected: set) -> bool:
        while not self.cache.reserve(request.arrival.request_id, target):
            candidates = [r for r in self.active if r is not request and r not in protected]
            if not candidates:
                return False
            victim = max(candidates, key=lambda r: self.policy.key(r, self.now))
            self._preempt(victim)
        return True

    def _select_batch(self) -> list[tuple[RequestState, int, bool]]:
        cfg = self.config
        self._admit()
        # Decode-first mixed batches, then partial/new prefills and recovery work.
        candidates = sorted(
            self.active, key=lambda r: (not r.is_decode, self.policy.key(r, self.now))
        )
        batch = []
        protected: set[RequestState] = set()
        budget = cfg.max_batched_tokens
        for request in candidates:
            if not request.running or not budget or len(batch) >= cfg.max_sequences:
                continue
            decode = request.is_decode
            tokens = (
                1
                if decode
                else min(request.next_context - request.computed, cfg.prefill_chunk_size, budget)
            )
            if self._reserve(request, request.computed + tokens, protected):
                batch.append((request, tokens, decode))
                protected.add(request)
                budget -= tokens
        return batch

    def _work(self, batch) -> BatchWork:
        prefill = decode = attention = context = 0
        for request, tokens, is_decode in batch:
            if is_decode:
                decode += tokens
                context += request.computed + tokens
            else:
                prefill += tokens
                # Sum of causal attention lengths for the scheduled chunk.
                attention += tokens * request.computed + tokens * (tokens + 1) // 2
        return BatchWork(prefill, decode, attention, context, len(batch))

    def _new_prediction(self, request: RequestState, emitted: int) -> int | None:
        if not self.config.policy.startswith("predicted"):
            return None
        prediction = self.predictions.latest(
            request.prompt.prompt_id, emitted - 1, initial=self.config.policy.endswith("sjf")
        )
        if prediction and prediction[0] > request.last_prediction_position:
            return prediction[0]
        return None

    def run(self) -> SimulationResult:
        started = time.perf_counter()
        while self.pending < len(self.states) or self.waiting or self.active:
            if self.config.stop_at_s is not None and self.now >= self.config.stop_at_s:
                break
            self._enqueue()
            if not self.waiting and not self.active:
                next_arrival = self.states[self.pending].arrival.arrival_time_s
                self.now = (
                    min(next_arrival, self.config.stop_at_s)
                    if self.config.stop_at_s is not None
                    else next_arrival
                )
                continue
            self.iterations += 1
            if self.iterations > self.config.max_iterations:
                raise RuntimeError("iteration limit reached; inspect capacity, load, and policy")
            selection_start = time.perf_counter()
            batch = self._select_batch()
            self.scheduling_wall_s += time.perf_counter() - selection_start
            if not batch:
                raise RuntimeError("no runnable batch; KV allocation cannot make progress")
            work = self._work(batch)
            updates = {}
            for request, tokens, _ in batch:
                if request.computed + tokens == request.next_context:
                    position = self._new_prediction(request, request.emitted + 1)
                    if position is not None:
                        updates[request] = position
            duration = self.timer.duration(work, len(updates))
            finish = self.now + duration
            for request, _, _ in batch:
                if request.first_scheduled_s is None:
                    request.first_scheduled_s = self.now
            self._event(
                "batch_start",
                duration_s=duration,
                work=asdict(work),
                request_ids=[r.arrival.request_id for r, _, _ in batch],
            )
            if self.config.stop_at_s is not None and finish > self.config.stop_at_s:
                self.now = self.config.stop_at_s
                self._enqueue()
                break  # In-flight work produces no completed tokens before cutoff.
            self.now = finish
            self._enqueue()  # Arrivals during a batch cannot join that batch.
            self.prefill_tokens += work.prefill_tokens
            self.decode_tokens += work.decode_tokens
            self.prediction_updates += len(updates)
            for request, tokens, _ in batch:
                before = request.computed
                request.computed += tokens
                request.recomputed_tokens += max(
                    0, min(request.computed, request.recover_to) - before
                )
                request.last_service_s = finish
                self.cache.publish(request.arrival.request_id, request.keys, request.computed)
                if request in updates:
                    request.last_prediction_position = updates[request]
                if request.computed == request.next_context:
                    request.emitted += 1
                    request.token_times.append(finish)
                    end = self.config.measurement_end_s
                    if finish >= self.config.measurement_start_s and (end is None or finish < end):
                        self.output_in_window += 1
                    if request.emitted == request.prompt.output_length:
                        request.finish_s = finish
                        request.running = False
                        self.active.remove(request)
                        self.cache.release(request.arrival.request_id)
                        self._event("complete", request_id=request.arrival.request_id)
            self._event(
                "batch_end",
                waiting=len(self.waiting),
                running=len(self.active),
                active_kv_blocks=self.cache.active_blocks,
            )
            if self.config.check_invariants:
                self.cache.check_invariants()
                assert len(self.active) <= self.config.max_running
                assert len(batch) <= self.config.max_sequences
                assert work.prefill_tokens + work.decode_tokens <= self.config.max_batched_tokens
                for request, _, _ in batch:
                    assert request.arrival.arrival_time_s <= request.first_scheduled_s
                    assert (
                        request.computed
                        <= len(request.prompt.prompt_token_ids) + request.emitted - 1
                    )
                    assert request.emitted <= request.prompt.output_length
        return SimulationResult(
            [request.result() for request in self.states],
            {
                "simulated_end_s": self.now,
                "iterations": self.iterations,
                "prefill_tokens_executed": self.prefill_tokens,
                "decode_tokens_executed": self.decode_tokens,
                "prediction_updates": self.prediction_updates,
                "prediction_missing_prompts": len(
                    {
                        r.prompt.prompt_id
                        for r in self.states
                        if r.prompt.prompt_id not in self.predictions.values
                    }
                )
                if self.config.policy.startswith("predicted")
                else 0,
                "prefix_cache_hit_tokens": self.cache.hit_tokens,
                "prefix_cache_query_tokens": self.cache.query_tokens,
                "cache_evictions": self.cache.evictions,
                "peak_active_kv_blocks": self.cache.peak_active_blocks,
                "peak_waiting_requests": self.peak_waiting,
                "peak_running_requests": self.peak_running,
                "output_tokens_in_measurement_window": self.output_in_window,
                "scheduler_wall_s": self.scheduling_wall_s,
                "simulator_wall_s": time.perf_counter() - started,
            },
            asdict(self.config),
            asdict(self.timing_config),
        )
