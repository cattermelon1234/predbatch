"""Batch execution costs in seconds: explicit analytic assumptions or measured profiles."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class BatchWork:
    prefill_tokens: int
    decode_tokens: int
    prefill_attention_pairs: int
    decode_context_tokens: int
    sequences: int


@dataclass(frozen=True)
class TimingConfig:
    # Illustrative coefficients, NOT hardware measurements.
    fixed_s: float = 0.001
    prefill_token_s: float = 0.00002
    decode_token_s: float = 0.00005
    prefill_attention_pair_s: float = 0.000000001
    decode_context_token_s: float = 0.00000001
    scheduler_s: float = 0.0
    prediction_s: float = 0.0
    noise_cv: float = 0.0
    profile_path: str | None = None

    def __post_init__(self) -> None:
        values = asdict(self)
        values.pop("profile_path")
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("timing coefficients must be finite and nonnegative")
        if not any(v > 0 for k, v in values.items() if k not in {"noise_cv", "prediction_s"}):
            raise ValueError("batch execution cost must be positive")


class BatchTimer:
    def __init__(self, config: TimingConfig, seed: int):
        self.config = config
        self.rng = random.Random(seed)
        self.profile = []
        if config.profile_path:
            data = json.loads(Path(config.profile_path).read_text())
            if not data.get("hardware") or not data.get("model"):
                raise ValueError("timing profile must identify hardware and model")
            for point in data["points"]:
                work = BatchWork(**point["work"])
                duration = float(point["duration_s"])
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("profile durations must be positive and finite")
                if any(value < 0 for value in asdict(work).values()):
                    raise ValueError("profile work quantities must be nonnegative")
                self.profile.append((work, duration))
            if not self.profile:
                raise ValueError("timing profile must have at least one point")

    def duration(self, work: BatchWork, prediction_updates: int = 0) -> float:
        cfg = self.config
        if self.profile:
            # Inverse-distance interpolation in log work space. Exact points
            # reproduce their measured duration. Extrapolation is approximate.
            distances = []
            for point, duration in self.profile:
                distance = sum(
                    (math.log1p(a) - math.log1p(b)) ** 2
                    for a, b in zip(asdict(point).values(), asdict(work).values(), strict=True)
                )
                if distance < 1e-15:
                    base = duration
                    break
                distances.append((1 / distance, duration))
            else:
                nearest = sorted(distances, reverse=True)[:4]
                base = sum(weight * duration for weight, duration in nearest) / sum(
                    w for w, _ in nearest
                )
        else:
            base = (
                cfg.fixed_s
                + cfg.prefill_token_s * work.prefill_tokens
                + cfg.decode_token_s * work.decode_tokens
                + cfg.prefill_attention_pair_s * work.prefill_attention_pairs
                + cfg.decode_context_token_s * work.decode_context_tokens
            )
        if cfg.noise_cv:
            sigma = math.sqrt(math.log1p(cfg.noise_cv**2))
            base *= self.rng.lognormvariate(-sigma * sigma / 2, sigma)
        result = base + cfg.scheduler_s + prediction_updates * cfg.prediction_s
        if not math.isfinite(result) or result <= 0:
            raise ValueError("batch duration must be positive and finite")
        return result
