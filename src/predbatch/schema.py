"""Serializable inputs shared by preparation, replay, and simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    prompt_token_ids: tuple[int, ...]
    output_length: int
    output_token_ids: tuple[int, ...] = ()
    split: str = "test"
    conversation_id: str = ""
    output_length_source: str = "synthetic"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt_id or not self.prompt_token_ids:
            raise ValueError("prompt_id and prompt_token_ids must be nonempty")
        if (
            isinstance(self.output_length, bool)
            or not isinstance(self.output_length, int)
            or self.output_length < 1
        ):
            raise ValueError("output_length must be a positive integer")
        if self.output_token_ids and len(self.output_token_ids) != self.output_length:
            raise ValueError("output token count does not match output_length")
        for token in (*self.prompt_token_ids, *self.output_token_ids):
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < 2**32:
                raise ValueError("token IDs must be unsigned 32-bit integers")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")


@dataclass(frozen=True)
class Arrival:
    request_id: str
    arrival_time_s: float
    prompt_id: str

    def __post_init__(self) -> None:
        if not self.request_id or not self.prompt_id:
            raise ValueError("request and prompt IDs must be nonempty")
        if not math.isfinite(self.arrival_time_s) or self.arrival_time_s < 0:
            raise ValueError("arrival_time_s must be finite and nonnegative")
