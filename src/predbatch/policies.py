"""Policies consume observable progress; only explicit oracle policies see true lengths."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass

from predbatch.io import read_jsonl

POLICIES = (
    "fcfs",
    "round-robin",
    "las",
    "prompt-length",
    "oracle-sjf",
    "oracle-srtf",
    "predicted-sjf",
    "predicted-srtf",
)


@dataclass(frozen=True)
class Prediction:
    prompt_id: str
    generated_tokens: int
    remaining_tokens: float

    def __post_init__(self) -> None:
        if (
            not self.prompt_id
            or not isinstance(self.generated_tokens, int)
            or self.generated_tokens < 0
        ):
            raise ValueError(
                "prediction checkpoint must have an ID and nonnegative integer position"
            )
        if not math.isfinite(self.remaining_tokens) or self.remaining_tokens < 0:
            raise ValueError("predicted remaining length must be finite and nonnegative")


class PredictionTable:
    def __init__(self, predictions=()):
        grouped = defaultdict(dict)
        for prediction in predictions:
            if prediction.generated_tokens in grouped[prediction.prompt_id]:
                raise ValueError("duplicate prediction checkpoint")
            grouped[prediction.prompt_id][prediction.generated_tokens] = prediction.remaining_tokens
        self.values = {key: sorted(value.items()) for key, value in grouped.items()}
        self.positions = {key: [t for t, _ in value] for key, value in self.values.items()}

    @classmethod
    def load(cls, path: str) -> PredictionTable:
        return cls(Prediction(**row) for row in read_jsonl(path))

    def latest(
        self, prompt_id: str, observed_tokens: int, *, initial: bool = False
    ) -> tuple[int, float] | None:
        positions = self.positions.get(prompt_id, [])
        index = bisect.bisect_right(positions, 0 if initial else observed_tokens) - 1
        return self.values[prompt_id][index] if index >= 0 else None


class Policy:
    def __init__(self, name: str, predictions: PredictionTable, aging_s: float, max_wait_s: float):
        if name not in POLICIES:
            raise ValueError(f"unknown policy: {name}")
        self.name = name
        self.predictions = predictions
        self.aging_s = aging_s
        self.max_wait_s = max_wait_s

    def key(self, request, now: float) -> tuple:
        arrival = request.arrival.arrival_time_s
        last_service = request.last_service_s if request.last_service_s is not None else arrival
        wait = now - last_service
        urgent = self.max_wait_s > 0 and wait >= self.max_wait_s
        name = self.name
        if name == "fcfs":
            score = arrival
        elif name == "round-robin":
            score = last_service
        elif name == "las":
            score = request.emitted
        elif name == "prompt-length":
            score = len(request.prompt.prompt_token_ids)
        elif name.startswith("oracle"):
            score = request.prompt.output_length - (request.emitted if name.endswith("srtf") else 0)
        else:
            # A serving-model hidden state does not exist for an untouched prompt.
            # Prefill therefore uses FCFS. Predictions become visible only after
            # a forward pass; emitted-1 tokens have actually been processed.
            prediction = None
            if request.emitted:
                prediction = self.predictions.latest(
                    request.prompt.prompt_id, request.emitted - 1, initial=name.endswith("sjf")
                )
            if prediction is None:
                return (0 if urgent else 1, 1, arrival, arrival, request.order)
            position, remaining = prediction
            score = (
                max(1.0, remaining - (request.emitted - position))
                if name.endswith("srtf")
                else remaining
            )
        if self.aging_s > 0 and name not in {"fcfs", "round-robin"}:
            score /= 1 + wait / self.aging_s
        return (0 if urgent else 1, 0, score, arrival, request.order)
