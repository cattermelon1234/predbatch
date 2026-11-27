"""Seeded Poisson/Gamma arrival traces with explicitly controlled prompt reuse."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from predbatch.schema import Arrival


@dataclass(frozen=True)
class TrafficConfig:
    count: int = 1000
    rate: float = 10.0
    seed: int = 42
    burstiness: float = 1.0
    sampling: str = "replacement"
    hot_fraction: float = 0.1
    hot_probability: float = 0.8

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("count must be positive")
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("rate must be finite and positive")
        if not math.isfinite(self.burstiness) or self.burstiness <= 0:
            raise ValueError("burstiness must be finite and positive")
        if self.sampling not in {"replacement", "shuffle", "hotset"}:
            raise ValueError("sampling must be replacement, shuffle, or hotset")
        if not 0 < self.hot_fraction < 1 or not 0 <= self.hot_probability <= 1:
            raise ValueError("invalid hotset fractions")


def generate_arrivals(prompt_ids: list[str], config: TrafficConfig) -> list[Arrival]:
    if not prompt_ids or len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("prompt pool must be nonempty with unique IDs")
    timing_rng = random.Random(config.seed)
    prompt_rng = random.Random(config.seed + 1)
    pool = sorted(prompt_ids)
    prompt_rng.shuffle(pool)
    if config.sampling == "shuffle" and config.count > len(pool):
        raise ValueError("shuffle sampling requires count <= prompt pool size")
    if config.sampling == "hotset" and len(pool) < 2:
        raise ValueError("hotset sampling needs at least two prompts")
    boundary = max(1, min(len(pool) - 1, int(len(pool) * config.hot_fraction)))
    hot_pool = pool[:boundary] if config.sampling == "hotset" else []
    cold_pool = pool[boundary:] if config.sampling == "hotset" else []
    arrivals = []
    now = 0.0
    for i in range(config.count):
        now += timing_rng.gammavariate(config.burstiness, 1 / (config.rate * config.burstiness))
        if config.sampling == "shuffle":
            prompt_id = pool[i]
        elif config.sampling == "hotset":
            candidates = hot_pool if prompt_rng.random() < config.hot_probability else cold_pool
            prompt_id = prompt_rng.choice(candidates)
        else:
            prompt_id = prompt_rng.choice(pool)
        arrivals.append(Arrival(f"r{i:08d}", now, prompt_id))
    return arrivals
