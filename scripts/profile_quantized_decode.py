"""Profile matched, fully warmed Vicuna decode batches."""
import argparse
import json
import os
from collections import defaultdict
from functools import wraps
from pathlib import Path
from time import perf_counter_ns

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["PREDBATCH_PROFILE_DECODE_STEPS"] = "0"

import nvtx
import torch

from kv_admission_replay import DECODE_ARMS, PREDICTOR, decode_policy
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.worker.gpu.decode_step_groups import DecodeStepPolicy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True, help="Pinned local AWQ snapshot")
parser.add_argument("--trace", type=Path, required=True, help="Private serving replay tape")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
output_directory = args.out
output_directory.mkdir(parents=True, exist_ok=True)
reference = json.loads(args.trace.read_text())
lengths = (16, 24, 33, 42, 53, 67, 79, 96)
selected = [
    item for item in reference["requests"]
    if len(item["prompt"]) <= 160 and len(item["output"]) >= max(lengths)
][:len(lengths)]
if len(selected) != len(lengths):
    raise ValueError("Profile needs eight prompts of at most 160 tokens with 96+ output tokens")
expected = [item["output"][:limit] for item, limit in zip(selected, lengths, strict=True)]

llm = LLM(
    model=str(args.model.resolve()),
    tokenizer_mode="slow",
    dtype="float16",
    generation_config="vllm",
    max_model_len=4096,
    max_num_seqs=16,
    max_num_batched_tokens=2048,
    gpu_memory_utilization=0.90,
    async_scheduling=False,
    enable_prefix_caching=False,
    enable_trace_replay=True,
    quantization="awq_marlin",
    load_format="safetensors",
    num_gpu_blocks_override=256,
    additional_config={
        "decode_step_groups": {"batch_statistic": "minimum"},
        "length_aware_scheduler": {"predictor_checkpoint": str(PREDICTOR.resolve())},
    },
)
engine = llm.llm_engine
core = engine.engine_core.engine_core
scheduler = core.scheduler
arms = DECODE_ARMS
measurements = None
serial = 0

def timed(original, phase):
    @wraps(original)
    def call(*args, **kwargs):
        if measurements is None:
            return original(*args, **kwargs)
        start = perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            measurements[phase][0] += perf_counter_ns() - start
            measurements[phase][1] += 1
    return call

scheduler_module.check_stop = timed(scheduler_module.check_stop, "cpu_stop_check")
scheduler.schedule = timed(scheduler.schedule, "cpu_schedule")
scheduler.update_from_output = timed(scheduler.update_from_output, "cpu_output_update")
core.model_executor.execute_model = timed(core.model_executor.execute_model, "host_dispatch")
core.model_executor.sample_tokens = timed(core.model_executor.sample_tokens, "host_sample_and_wait")
original_consume = core._consume_decode_group

def consume(scheduled, group):
    group.commit = timed(group.commit, "host_group_commit")
    return original_consume(scheduled, group)

core._consume_decode_group = consume

def run_case(arm, trial, traced=False, warmup=False):
    global measurements, serial
    config = decode_policy(arm).get("decode_step_groups")
    core.decode_step_policy = DecodeStepPolicy(**config) if config else None
    serial += 1
    for index, (item, tape) in enumerate(zip(selected, expected, strict=True)):
        params = SamplingParams(
            temperature=0, max_tokens=len(tape), detokenize=False,
            output_kind=RequestOutputKind.DELTA, trace_decode_token_ids=tape,
        )
        engine.add_request(f"case-{serial}-{index}", {"prompt_token_ids": item["prompt"]}, params)

    collected = defaultdict(list)

    def collect(outputs):
        for output in outputs:
            for completion in output.outputs:
                collected[output.request_id].extend(completion.token_ids)

    collect(engine.step())
    assert len(collected) == len(expected) and all(len(t) == 1 for t in collected.values())
    torch.cuda.synchronize()
    source_steps = core.num_executed_steps
    timings = defaultdict(lambda: [0, 0])
    if not warmup and not traced:
        measurements = timings
    label = f"decode-audit/{len(expected)}/{arm}"
    context = nvtx.annotate(label) if traced else nvtx.annotate("decode-audit-untraced")
    with context:
        start = perf_counter_ns()
        while engine.has_unfinished_requests():
            collect(engine.step())
        torch.cuda.synchronize()
        elapsed = perf_counter_ns() - start
    measurements = None
    assert sorted(collected.values()) == sorted(expected), (arm, list(map(len, collected.values())))
    row = dict(
        arm=arm, batch=len(expected), trial=trial, traced=traced,
        output_tokens=sum(lengths) - len(expected), decode_iterations=max(lengths) - 1,
        wall_ns=elapsed, scheduler_round_trips=core.num_executed_steps-source_steps,
        times={phase: dict(ns=values[0], calls=values[1]) for phase,values in timings.items()},
    )
    if not warmup:
        print(json.dumps(row), flush=True)
    return row

for arm in arms:
    run_case(arm, 0, warmup=True)
plain = []
for trial, arm_order in enumerate((arms, tuple(reversed(arms)), arms), 1):
    plain.extend(run_case(arm, trial) for arm in arm_order)
(output_directory / "host_timings.json").write_text(json.dumps(plain, indent=2))
torch.cuda.cudart().cudaProfilerStart()
traced = [run_case(arm, 1, traced=True) for arm in arms]
torch.cuda.cudart().cudaProfilerStop()
(output_directory / "trace_timings.json").write_text(json.dumps(traced, indent=2))
