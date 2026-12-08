# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step CPU timing of the engine core loop (research instrumentation).

Enabled by setting `VLLM_STEP_TIMING_PATH` to a JSONL output path. Each call
of `EngineCore.step_fn` produces one record with the wall time spent in each
phase during that call:

- `schedule_ms`: `Scheduler.schedule()`
- `execute_ms`: `execute_model()` dispatch (CPU input prep and kernel launch
  for the in-process executor; returns before the GPU finishes)
- `sample_ms`: `sample_tokens()` dispatch
- `wait_ms`: blocking on the model output (GPU time not overlapped with CPU)
- `update_ms`: `Scheduler.update_from_output()`
- `step_ms`: the whole `step_fn` call
- `gap_ms`: time since the previous `step_fn` returned (input handling,
  output queueing, post-step hooks)

With async scheduling, one call may only schedule and dispatch while a later
call waits and updates, so phases of one batch can appear in different
records. `sched_tokens`/`sched_reqs` describe the batch scheduled in that call.
"""

import json
import os
import time
from collections.abc import Callable
from typing import Any

_FLUSH_EVERY = 256


class StepTimer:
    def __init__(self, engine: Any, path: str) -> None:
        self._engine = engine
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._file = open(path, "a", buffering=1 << 20)  # noqa: SIM115
        self._buffered = 0
        self._index = 0
        self._prev_end: float | None = None
        self._rec: dict[str, Any] = {}
        self._mode = "sync" if engine.batch_queue is None else "batch_queue"

        self._wrap(engine.scheduler, "schedule", "schedule_ms", self._on_schedule)
        self._wrap(engine.scheduler, "update_from_output", "update_ms")
        self._wrap(engine.model_executor, "execute_model", "execute_ms")
        self._wrap(engine.model_executor, "sample_tokens", "sample_ms")
        self._wrap(engine, "_wait_for_output", "wait_ms")
        engine.step_fn = self._timed_step(engine.step_fn)

    def _wrap(
        self,
        obj: Any,
        name: str,
        key: str,
        on_result: Callable[[Any], None] | None = None,
    ) -> None:
        inner = getattr(obj, name)
        perf_counter = time.perf_counter

        def timed(*args, **kwargs):
            start = perf_counter()
            result = inner(*args, **kwargs)
            self._rec[key] = self._rec.get(key, 0.0) + (perf_counter() - start) * 1e3
            if on_result is not None:
                on_result(result)
            return result

        setattr(obj, name, timed)

    def _on_schedule(self, scheduler_output: Any) -> None:
        self._rec["sched_tokens"] = scheduler_output.total_num_scheduled_tokens
        self._rec["sched_reqs"] = len(scheduler_output.num_scheduled_tokens)

    def _timed_step(self, inner: Callable[[], Any]) -> Callable[[], Any]:
        perf_counter = time.perf_counter
        scheduler = self._engine.scheduler

        def step():
            start = perf_counter()
            self._rec = {}
            result = inner()
            end = perf_counter()
            rec = self._rec
            rec["i"] = self._index
            rec["t"] = start
            rec["step_ms"] = (end - start) * 1e3
            if self._prev_end is not None:
                rec["gap_ms"] = (start - self._prev_end) * 1e3
            rec["mode"] = self._mode
            rec["model_executed"] = bool(result[1])
            rec["emitted"] = result[0] is not None and bool(result[0])
            rec["running"] = len(scheduler.running)
            rec["waiting"] = len(scheduler.waiting)
            self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self._index += 1
            self._buffered += 1
            self._prev_end = end
            if self._buffered >= _FLUSH_EVERY or not scheduler.has_requests():
                self.flush()
            return result

        return step

    def flush(self) -> None:
        if self._buffered:
            self._file.flush()
            self._buffered = 0

    def close(self) -> None:
        self.flush()
        self._file.close()
