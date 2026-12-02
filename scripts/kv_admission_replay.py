"""Capture a fixed token trace and benchmark KV-aware FCFS admission."""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import random
import statistics
from itertools import product
from pathlib import Path
from time import perf_counter

ARMS = ("stock", "fixed-32", "fixed-64", "mlp", "oracle")
SJF_ARMS = ("sjf-prefix", "sjf-decode", "sjf-sum")
CASES = ((4.0, 192), (4.0, 128))
DECODE_STATISTICS = {
    "adaptive-minimum": "minimum",
    "adaptive-p10": "p10",
    "adaptive-oracle-minimum": "minimum",
}
DECODE_ARMS = (
    "stock", "fixed-1", "fixed-2", "fixed-4", "fixed-8", "fixed-16", *DECODE_STATISTICS
)
DATASET = Path("data/vicuna13b-test-any-turn.jsonl")
MODEL_PATH = Path("runs/vicuna-baseline/model-path.txt")
DATASET_HASH = Path("runs/lease-replay-any-turn/dataset.sha256")
PREDICTOR = Path("models/vicuna-length-predictor/mlp128.safetensors")
OUT = Path("runs/kv-admission")
MAX_CONTEXT = 4096


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_settings(model):
    return dict(
        model=model,
        tokenizer_mode="slow",
        dtype="float16",
        generation_config="vllm",
        max_model_len=MAX_CONTEXT,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.90,
        async_scheduling=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    )


def capture(args):
    from vllm import LLM, SamplingParams
    from vllm.length_aware.oracle import prompt_token_key

    dataset_hash = sha256(DATASET)
    if dataset_hash != DATASET_HASH.read_text().split()[0]:
        raise ValueError("Held-out replay dataset hash differs from the recorded workload")
    if args.trace.exists():
        raise FileExistsError(args.trace)
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    random.Random(42).shuffle(rows)
    if not 0 < args.num_prompts <= len(rows):
        raise ValueError("Number of prompts exceeds the verified workload")
    rows = rows[:args.num_prompts]
    model = MODEL_PATH.read_text().strip()
    llm = LLM(**engine_settings(model))
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.encode(row["prompt"]) for row in rows]
    if [prompt_token_key(prompt) for prompt in prompts] != [
        row["prompt_token_sha256"] for row in rows
    ]:
        raise ValueError("Tokenizer does not reproduce the recorded prompt tokens")
    options = [
        SamplingParams(
            temperature=0,
            detokenize=False,
            max_tokens=min(args.output_cap, MAX_CONTEXT - len(prompt)),
        )
        for prompt in prompts
    ]
    results = llm.generate(
        [{"prompt_token_ids": prompt} for prompt in prompts], options, use_tqdm=True
    )
    trace = [
        {"prompt": prompt, "output": list(result.outputs[0].token_ids)}
        for prompt, result in zip(prompts, results, strict=True)
    ]
    if any(not request["output"] for request in trace):
        raise RuntimeError("Every reference request must have an output token")
    write_json(args.trace, {"model": model, "dataset_sha256": dataset_hash, "requests": trace})


def arrivals(count, rate, seed):
    random_source = random.Random(seed)
    times = [0.0]
    for _ in range(count - 1):
        times.append(times[-1] + random_source.expovariate(rate))
    return times


def decode_policy(arm):
    if arm == "stock":
        return {}
    if arm.startswith("fixed-"):
        return {"decode_step_groups": {"cap": int(arm.removeprefix("fixed-"))}}
    group = {"batch_statistic": DECODE_STATISTICS[arm]}
    if arm == "adaptive-oracle-minimum":
        group["oracle"] = True
        return {"decode_step_groups": group}
    return {
        "decode_step_groups": group,
        "length_aware_scheduler": {"predictor_checkpoint": str(PREDICTOR.resolve())},
    }


async def run(args):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.core.sched.kv_admission_scheduler import MEASURED_REQUEST_PREFIX
    from vllm.v1.engine.async_llm import AsyncLLM

    if not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("The arrival rate must be positive and finite")
    if args.kv_blocks is not None and args.kv_blocks <= 0:
        raise ValueError("The KV block limit must be positive")
    data = json.loads(args.trace.read_text())
    requests = data["requests"]
    if not requests or any(
        not item["output"] or len(item["prompt"]) + len(item["output"]) > MAX_CONTEXT
        for item in requests
    ):
        raise ValueError("Invalid input or output lengths in replay trace")
    block_label = args.kv_blocks if args.kv_blocks is not None else "default"
    name = f"{args.arm}-r{args.rate:g}-s{args.seed}-kv{block_label}"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / f"{name}.json"
    scheduler_path = out / f"{name}.scheduler.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    scheduler_path.unlink(missing_ok=True)

    awq = args.awq_model is not None
    if awq and args.arm not in DECODE_ARMS:
        raise ValueError("Choose a grouped-decode policy when using --awq-model")
    if not awq and args.arm not in ARMS + SJF_ARMS:
        raise ValueError("This decode policy requires --awq-model")
    if awq:
        model_options = engine_settings(str(args.awq_model.resolve()))
        model_options.update(quantization="awq_marlin", load_format="safetensors")
        config = decode_policy(args.arm)
        engine_options = {}
        needs_predictor = "length_aware_scheduler" in config
    else:
        model_options = engine_settings(data["model"])
        config = {"kv_admission_replay": {
            "arm": args.arm,
            "summary_path": str(scheduler_path),
            "measured_requests": len(requests),
        }}
        needs_predictor = args.arm == "mlp" or args.arm in SJF_ARMS
        if needs_predictor:
            config["length_aware_scheduler"] = {
                "predictor_checkpoint": str(PREDICTOR.resolve()),
                "lease_iterations": 8,
            }
        scheduler_class = (
            "SJFScoreReplayScheduler" if args.arm in SJF_ARMS else "KVAdmissionScheduler"
        )
        engine_options = {
            "scheduler_cls": f"vllm.v1.core.sched.kv_admission_scheduler.{scheduler_class}",
        }
    if needs_predictor and not PREDICTOR.is_file():
        raise FileNotFoundError(PREDICTOR)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            **model_options,
            **engine_options,
            num_gpu_blocks_override=args.kv_blocks,
            enable_trace_replay=True,
            additional_config=config,
        )
    )

    async def generate(item, req_id, desired_time):
        await asyncio.sleep(max(0, desired_time - perf_counter()))
        start = perf_counter()
        chunks = []
        tokens = []
        params = SamplingParams(
            temperature=0,
            max_tokens=len(item["output"]),
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
            trace_decode_token_ids=item["output"],
        )
        async for result in engine.generate({"prompt_token_ids": item["prompt"]}, params, req_id):
            ids = result.outputs[0].token_ids
            if ids:
                chunks.append(perf_counter())
                tokens.extend(ids)
        if tokens != item["output"]:
            raise RuntimeError(f"Output diverged from the frozen trace for {req_id}")
        latency = chunks[-1] - start
        ttft = chunks[0] - start
        return {
            "input_tokens": len(item["prompt"]),
            "output_tokens": len(tokens),
            "ttft_ms": 1000 * ttft,
            "e2e_ms": 1000 * latency,
            "tpot_ms": 1000 * (latency - ttft) / (len(tokens) - 1) if len(tokens) > 1 else None,
        }

    try:
        await asyncio.gather(*(
            generate(item, f"kv-warmup-{i}", perf_counter())
            for i, item in enumerate(requests[:4])
        ))
        if not await engine.reset_prefix_cache():
            raise RuntimeError("Could not reset warmup prefix cache")
        schedule = arrivals(len(requests), args.rate, args.seed)
        origin = perf_counter()
        results = await asyncio.gather(*(
            generate(item, f"{MEASURED_REQUEST_PREFIX}{i}", origin + offset)
            for i, (item, offset) in enumerate(zip(requests, schedule, strict=True))
        ))
        duration = perf_counter() - origin
        if awq:
            scheduler = {
                "model_revision": args.awq_model.name,
                "quantization": "awq_marlin",
                "kv_blocks_requested": args.kv_blocks,
            }
        else:
            scheduler = json.loads(scheduler_path.read_text())
            if needs_predictor and scheduler["mlp_predictions"] != len(requests):
                raise RuntimeError("Missing a post-prefill prediction on at least one request")
            if args.kv_blocks is not None and scheduler["actual_kv_blocks"] != args.kv_blocks:
                raise RuntimeError("The actual KV cache size differs from the requested limit")
    finally:
        engine.shutdown(timeout=10 if awq else None)

    import numpy as np

    totals = sum(row["output_tokens"] for row in results)
    summary = {
        "arm": args.arm,
        "offered_requests_per_s": args.rate,
        "seed": args.seed,
        "trace_sha256": sha256(args.trace),
        "completed": len(results),
        "duration_s": duration,
        "output_tokens": totals,
        "output_tokens_per_s": totals / duration,
        "requests_per_s": len(results) / duration,
        **scheduler,
    }
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = [row[key] for row in results if row[key] is not None]
        summary[f"mean_{key}"] = statistics.mean(values) if values else None
        summary[f"p95_{key}"] = float(np.percentile(values, 95)) if values else None
    write_json(result_path, {**summary, "per_request": results})
    print(json.dumps(summary, indent=2))


def report(args):
    rows = []
    for path in sorted(args.out.glob("*.json")):
        if path.name.endswith(".scheduler.json"):
            continue
        record = json.loads(path.read_text())
        if "per_request" in record:
            del record["per_request"]
            rows.append(record)
    if not rows:
        raise ValueError(f"No completed trials in {args.out}")
    if len({row["trace_sha256"] for row in rows}) != 1:
        raise ValueError("Report requires one identical frozen workload across all trials")
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.out / "summary.csv")


def plan(args):
    print("condition,rate,kv_blocks,seed,arm")
    seeds = (42, 43, 44) if args.repeats else (42,)
    for (rate, blocks), seed, arm in product(CASES, seeds, ARMS):
        condition = "roomier" if blocks == 192 else "pressure-pilot"
        print(f"{condition},{rate:g},{blocks},{seed},{arm}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--repeats", action="store_true")
    p = commands.add_parser("capture")
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--output-cap", type=int, default=2048)
    p = commands.add_parser("run")
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--arm", choices=tuple(dict.fromkeys(ARMS + SJF_ARMS + DECODE_ARMS)), required=True)
    p.add_argument("--awq-model", type=Path)
    p.add_argument("--rate", type=float, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-blocks", type=int)
    p.add_argument("--out", type=Path, default=OUT)
    p = commands.add_parser("report")
    p.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    else:
        {"plan": plan, "capture": capture, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
