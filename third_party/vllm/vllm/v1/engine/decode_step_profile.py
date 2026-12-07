# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in NVTX markers for the synchronous PredBatch profiling run."""

from functools import wraps

import nvtx


def _profile(method, label):
    @wraps(method)
    def run(*args, **kwargs):
        with nvtx.annotate(f"predbatch/{label}"):
            return method(*args, **kwargs)

    return run


def install_decode_step_profile(core):
    if core.batch_queue is not None:
        raise ValueError("Decode step profiling requires synchronous scheduling")

    scheduler = core.scheduler
    schedule = scheduler.schedule

    @wraps(schedule)
    def profiled_schedule(*args, **kwargs):
        with nvtx.annotate("predbatch/schedule"):
            runnable_decode = {
                req.request_id
                for req in scheduler.running
                if req.num_output_tokens > 0
                and req.num_computed_tokens >= req.num_tokens - 1
            }
            output = schedule(*args, **kwargs)
        scheduled = output.num_scheduled_tokens
        decode = len(runnable_decode.intersection(scheduled))
        if decode and decode == len(scheduled) and sum(scheduled.values()) == decode:
            kind = "decode"
        elif decode:
            kind = "mixed"
        elif scheduled:
            kind = "prefill"
        else:
            kind = "empty"
        with nvtx.annotate(f"predbatch/work/{kind}/{decode}"):
            pass
        return output

    scheduler.schedule = profiled_schedule
    scheduler.update_from_output = _profile(scheduler.update_from_output, "output")
    core.model_executor.execute_model = _profile(core.model_executor.execute_model, "dispatch")
    core.model_executor.sample_tokens = _profile(core.model_executor.sample_tokens, "sample")
    core._wait_for_output = _profile(core._wait_for_output, "wait")
    core.step_fn = _profile(core.step_fn, "step")
