"""Command-line workflows; run `predbatch --help` for all entry points."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import sys
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

from predbatch import __version__
from predbatch.catalog import Catalog
from predbatch.io import atomic_text, file_sha256, read_jsonl, write_json, write_jsonl
from predbatch.metrics import save_run, write_comparison
from predbatch.policies import POLICIES, PredictionTable
from predbatch.prepare import prepare_huggingface, synthetic_catalog
from predbatch.schema import Arrival
from predbatch.simulator import SimulationConfig, Simulator
from predbatch.timing import TimingConfig
from predbatch.traffic import TrafficConfig, generate_arrivals


def new_output(path: str | Path) -> Path:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; use a new path")
    output.mkdir(parents=True)
    return output


def _configs(args) -> tuple[SimulationConfig, TimingConfig]:
    values = {}
    if args.config:
        with Path(args.config).open("rb") as stream:
            values = tomllib.load(stream)
        unknown = set(values) - {"simulation", "timing"}
        if unknown:
            raise ValueError(f"unknown config sections: {sorted(unknown)}")
    simulation = dict(values.get("simulation", {}))
    timing = dict(values.get("timing", {}))
    for key in asdict(SimulationConfig()):
        override = getattr(args, key, None)
        if override is not None:
            simulation[key] = override
    if args.profile:
        timing["profile_path"] = str(args.profile)
    return SimulationConfig(**simulation), TimingConfig(**timing)


def _provenance(args, catalog: Catalog) -> dict:
    value = {
        "predbatch_version": __version__,
        "python": platform.python_version(),
        "catalog_sha256": file_sha256(args.catalog),
        "trace_sha256": file_sha256(args.trace),
        "catalog_metadata": catalog.metadata(),
    }
    if args.predictions:
        value["predictions_sha256"] = file_sha256(args.predictions)
    if args.config:
        value["config_sha256"] = file_sha256(args.config)
    if args.profile:
        value["profile_sha256"] = file_sha256(args.profile)
    return value


def run_experiments(args, *, compare: bool) -> dict:
    cfg, timing = _configs(args)
    names = args.policies.split(",") if compare else [cfg.policy]
    if any(name not in POLICIES for name in names) or len(set(names)) != len(names):
        raise ValueError(f"policies must be unique names from {', '.join(POLICIES)}")
    if any(name.startswith("predicted") for name in names) and not args.predictions:
        raise ValueError("predicted policies require --predictions (exported head predictions)")
    predictions = PredictionTable.load(args.predictions) if args.predictions else PredictionTable()
    arrivals = [Arrival(**row) for row in read_jsonl(args.trace)]
    trace_metadata_path = Path(str(args.trace) + ".meta.json")
    if trace_metadata_path.exists():
        trace_metadata = json.loads(trace_metadata_path.read_text())
        if trace_metadata.get("catalog_sha256") != file_sha256(args.catalog):
            raise ValueError("trace was generated for a different catalog; regenerate the trace")
        if trace_metadata.get("trace_sha256") != file_sha256(args.trace):
            raise ValueError("trace content differs from its metadata hash; regenerate the trace")
    output = new_output(args.output)
    summaries = []
    with Catalog(args.catalog) as catalog:
        provenance = _provenance(args, catalog)
        if trace_metadata_path.exists():
            provenance["traffic_metadata"] = trace_metadata
        if timing.profile_path:
            provenance["profile_sha256"] = file_sha256(timing.profile_path)
        for name in names:
            cache_modes = [False, True] if compare and args.cache_ablation else [cfg.prefix_caching]
            for enabled in cache_modes:
                run_cfg = replace(cfg, policy=name, prefix_caching=enabled)
                run_output = (
                    output / f"{name}-cache-{'on' if enabled else 'off'}" if compare else output
                )
                if args.events:
                    with atomic_text(run_output / "events.jsonl") as stream:

                        def sink(event):
                            stream.write(json.dumps(event) + "\n")

                        result = Simulator(
                            catalog.get, arrivals, run_cfg, timing, predictions, sink
                        ).run()
                else:
                    result = Simulator(catalog.get, arrivals, run_cfg, timing, predictions).run()
                summary = save_run(run_output, result, provenance)
                summaries.append(summary)
    write_comparison(output, summaries)
    return {"output": str(output), "runs": len(summaries), "report": str(output / "report.md")}


def trace_command(args) -> dict:
    if Path(args.output).exists():
        raise FileExistsError(f"trace already exists: {args.output}")
    cfg = TrafficConfig(
        args.count,
        args.rate,
        args.seed,
        args.burstiness,
        args.sampling,
        args.hot_fraction,
        args.hot_probability,
    )
    with Catalog(args.catalog) as catalog:
        pool = catalog.ids(None if args.split == "all" else args.split)
        arrivals = generate_arrivals(pool, cfg)
        write_jsonl(args.output, (asdict(arrival) for arrival in arrivals))
        metadata = {
            "traffic": asdict(cfg),
            "split": args.split,
            "prompt_pool_size": len(pool),
            "catalog_sha256": file_sha256(args.catalog),
            "trace_sha256": file_sha256(args.output),
            "catalog_metadata": catalog.metadata(),
        }
        write_json(str(args.output) + ".meta.json", metadata)
    return {
        "trace": str(args.output),
        "requests": len(arrivals),
        "last_arrival_s": arrivals[-1].arrival_time_s,
    }


def demo_command(args) -> dict:
    output = new_output(args.output)
    catalog = output / "prompts.sqlite"
    synthetic_catalog(catalog, args.prompts, args.seed)
    trace = output / "arrivals.jsonl"
    trace_command(
        argparse.Namespace(
            catalog=catalog,
            output=trace,
            count=args.requests,
            rate=args.rate,
            seed=args.seed,
            burstiness=1.0,
            sampling="hotset",
            hot_fraction=0.1,
            hot_probability=0.8,
            split="test",
        )
    )
    settings = argparse.Namespace(
        catalog=catalog,
        trace=trace,
        output=output / "comparison",
        config=None,
        profile=None,
        predictions=None,
        policies="fcfs,round-robin,las,oracle-srtf",
        cache_ablation=True,
        events=args.events,
        max_batched_tokens=64,
        max_sequences=8,
        max_running=16,
        prefill_chunk_size=64,
        kv_blocks=512,
        block_size=16,
        check_invariants=True,
        seed=args.seed,
    )
    return run_experiments(settings, compare=True)


def _simulation_arguments(parser):
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="TOML with [simulation] and [timing]")
    parser.add_argument(
        "--profile", type=Path, help="JSON timing profile with model/hardware provenance"
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--events", action="store_true", help="write per-batch diagnostic events")
    for flag in (
        "max-batched-tokens",
        "max-sequences",
        "max-running",
        "prefill-chunk-size",
        "kv-blocks",
        "block-size",
        "seed",
        "max-iterations",
    ):
        parser.add_argument(f"--{flag}", type=int)
    for flag in (
        "aging-s",
        "max-wait-s",
        "stop-at-s",
        "measurement-start-s",
        "measurement-end-s",
        "ttft-slo-s",
        "tpot-slo-s",
        "e2e-slo-s",
    ):
        parser.add_argument(f"--{flag}", type=float)
    parser.add_argument("--prefix-caching", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--check-invariants", action=argparse.BooleanOptionalAction, default=None)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="PredBatch: reproducible CPU scheduling experiments")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="stream LMSYS or local JSONL into a token/length catalog"
    )
    prepare.add_argument(
        "--input", type=Path, help="local conversations or pretokenized JSONL; overrides --dataset"
    )
    prepare.add_argument("--dataset", default="lmsys/lmsys-chat-1m")
    prepare.add_argument("--dataset-revision", default="main")
    prepare.add_argument("--tokenizer")
    prepare.add_argument("--tokenizer-revision", default="main")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument(
        "--limit", type=int, help="accepted unique prompts; omit to process the full dataset"
    )
    prepare.add_argument("--max-context", type=int, default=8192)
    prepare.add_argument("--language")
    prepare.add_argument("--seed", type=int, default=42)

    synthetic = commands.add_parser(
        "synthetic", help="generate a local synthetic catalog, without downloads"
    )
    synthetic.add_argument("--output", type=Path, required=True)
    synthetic.add_argument("--count", type=int, default=100)
    synthetic.add_argument("--seed", type=int, default=42)

    inspect = commands.add_parser("inspect", help="inspect catalog counts and provenance")
    inspect.add_argument("--catalog", type=Path, required=True)

    traffic = commands.add_parser(
        "trace", help="generate Poisson or Gamma arrival timestamps and prompt IDs"
    )
    traffic.add_argument("--catalog", type=Path, required=True)
    traffic.add_argument("--output", type=Path, required=True)
    traffic.add_argument("--count", type=int, default=1000)
    traffic.add_argument("--rate", type=float, default=10)
    traffic.add_argument("--burstiness", type=float, default=1)
    traffic.add_argument("--seed", type=int, default=42)
    traffic.add_argument("--split", choices=("train", "validation", "test", "all"), default="test")
    traffic.add_argument(
        "--sampling", choices=("replacement", "shuffle", "hotset"), default="replacement"
    )
    traffic.add_argument("--hot-fraction", type=float, default=0.1)
    traffic.add_argument("--hot-probability", type=float, default=0.8)

    simulate = commands.add_parser("simulate", help="simulate one scheduling policy")
    _simulation_arguments(simulate)
    simulate.add_argument("--policy", choices=POLICIES)

    compare = commands.add_parser(
        "compare", help="replay identical arrivals across policies and cache modes"
    )
    _simulation_arguments(compare)
    compare.add_argument("--policies", default="fcfs,round-robin,las,oracle-srtf")
    compare.add_argument("--cache-ablation", action="store_true")

    demo = commands.add_parser("demo", help="run an end-to-end synthetic comparison")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    demo.add_argument("--prompts", type=int, default=100)
    demo.add_argument("--requests", type=int, default=300)
    demo.add_argument("--rate", type=float, default=100)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--events", action="store_true")

    collect = commands.add_parser(
        "collect", help="optional: generate target responses and hidden-state checkpoints"
    )
    collect.add_argument("--catalog", type=Path, required=True)
    collect.add_argument("--model", required=True)
    collect.add_argument("--revision", default="main")
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--device", default="cpu")
    collect.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    collect.add_argument(
        "--layers",
        default="-1",
        help="comma-separated hidden-state tuple indices, e.g. --layers=-1,-5",
    )
    collect.add_argument("--checkpoint-stride", type=int, default=32)
    collect.add_argument("--max-output", type=int, default=512)
    collect.add_argument("--limit", type=int, default=1000)
    collect.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
    collect.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="optional: train a small MLP on frozen hidden states")
    train.add_argument("--features", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--width", type=int, default=128)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=42)

    predict = commands.add_parser(
        "predict", help="optional: export head predictions for CPU replay"
    )
    predict.add_argument("--features", type=Path, required=True)
    predict.add_argument("--head", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--split", choices=("train", "validation", "test"), default="test")
    return root


def main(argv=None) -> None:
    arg_parser = parser()
    args = arg_parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if args.limit is not None and args.limit < 1:
                raise ValueError("limit must be positive")
            if args.max_context < 2:
                raise ValueError("max-context must be at least 2")
            result = prepare_huggingface(args)
        elif args.command == "synthetic":
            synthetic_catalog(args.output, args.count, args.seed)
            result = {"catalog": str(args.output)}
        elif args.command == "inspect":
            with Catalog(args.catalog) as catalog:
                result = {"counts": catalog.counts(), "metadata": catalog.metadata()}
        elif args.command == "trace":
            result = trace_command(args)
        elif args.command in {"simulate", "compare"}:
            result = run_experiments(args, compare=args.command == "compare")
        elif args.command == "demo":
            result = demo_command(args)
        else:
            from predbatch import learning

            result = {
                "collect": learning.collect,
                "train": learning.train,
                "predict": learning.predict,
            }[args.command](args)
    except (ValueError, TypeError, OSError, RuntimeError, sqlite3.Error) as exc:
        arg_parser.exit(2, f"predbatch: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
