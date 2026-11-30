"""Prefill-only vLLM extraction: one causal pass per prepared conversation."""

import argparse
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .export_vicuna_lmsys import file_sha256, write_json
from .prepare_vicuna_dataset import prepare_conversation
from .vicuna_shards import FeatureShards, prefix_features


class FrozenModelWorker:
    def inspect_prefill_model(self):
        model = self.get_model()
        model.requires_grad_(False)
        if any(hasattr(module, "qweight") for module in model.modules()):
            raise ValueError("Expected unquantized weights")
        return {"class": type(model).__name__, "frozen": True,
                "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()})}


def encode(llm, jobs):
    from vllm import PoolingParams

    outputs = llm.encode(
        [{"prompt_token_ids": job["input_ids"]} for job in jobs],
        pooling_params=PoolingParams(use_activation=False), pooling_task="token_embed", use_tqdm=False,
    )
    if len(outputs) != len(jobs):
        raise ValueError("Missing pooling outputs")
    for job, output in zip(jobs, outputs):
        if output.prompt_token_ids != job["input_ids"]:
            raise ValueError("Prompt/output alignment mismatch")
        yield output.outputs.data.detach().cpu().numpy()


def validate_causality(llm, tokenizer, context_limit):
    from fastchat.conversation import get_conv_template

    def conversation_factory():
        return get_conv_template("vicuna_v1.1")

    record = {"conversation_id": "synthetic-causal-check", "redacted": False, "conversation": [
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Describe a tree."},
        {"role": "assistant", "content": "A tree has a trunk and leaves."},
    ]}
    combined, _ = prepare_conversation(record, tokenizer, conversation_factory, context_limit, (set(), set()))
    boundary = combined["rows"][0]["prompt_token_count"]
    first = {"input_ids": combined["input_ids"][:boundary]}
    record["conversation"][1]["content"] = "An entirely different future answer about astronomy."
    altered, _ = prepare_conversation(record, tokenizer, conversation_factory, context_limit, (set(), set()))
    separate = list(encode(llm, [first]))[0]
    packed, changed = list(encode(llm, [combined, altered]))
    report = {}
    for name, candidate in (("packed_vs_separate", packed[:boundary]), ("changed_future_vs_separate", changed[:boundary])):
        difference = candidate.astype(np.float32) - separate.astype(np.float32)
        relative_l2 = float(np.linalg.norm(difference) / max(np.linalg.norm(separate.astype(np.float32)), 1e-12))
        report[name] = {"relative_l2": relative_l2, "max_abs": float(np.abs(difference).max())}
        if not np.isfinite(relative_l2) or relative_l2 > 0.01:
            raise ValueError(f"Causal feature check failed: {name}: {report[name]}")
    # Also checks native-value preservation and the absence of embedding L2 normalization.
    prefix_features(separate, boundary)
    norm = float(np.linalg.norm(separate[-1].astype(np.float32)))
    if np.isclose(norm, 1, atol=0.01):
        raise ValueError("Suspicious unit-norm output; embedding normalization may still be enabled")
    report["last_token_norm"] = norm
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory on the Lambda filesystem for durable shards")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if version("vllm").split("+")[0] != "0.20.2":
        raise RuntimeError("The extraction environment pins vLLM 0.20.2")
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.config import PoolerConfig

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 36 * 2**30:
        raise RuntimeError(
            f"{gpu.name} has only {gpu.total_memory / 2**30:.1f} GiB of GPU memory. "
            "This unquantized Vicuna-13B configuration requires a 40 GB-class GPU or larger "
            "(for example, an A100). FP16 weights alone need about 26 GB. "
        )
    source = json.loads((args.input / "manifest.json").read_text())
    if file_sha256(args.input / "inputs.jsonl") != source["inputs_sha256"]:
        raise ValueError("Prepared input checksum mismatch")
    if not source["counts"].get("conversations"):
        raise ValueError("No eligible conversations")
    engine_options = dict(
        model=source["model"], revision=source["model_revision"], tokenizer_revision=source["model_revision"],
        tokenizer_mode="slow", dtype="float16", quantization=None, runner="pooling", convert="embed",
        hf_overrides={"is_causal": True}, max_model_len=source["context_limit"],
        tensor_parallel_size=1, max_num_seqs=args.batch_size,
        max_num_batched_tokens=max(8192, source["context_limit"]), gpu_memory_utilization=0.85,
        attention_backend="TRITON_ATTN", enable_prefix_caching=False, enable_chunked_prefill=False,
        worker_extension_cls="scripts.extract_vicuna_features.FrozenModelWorker", seed=0,
    )
    manifest = {
        "schema": "lmsys-observed-length-prefill-v1", "source": source,
        "engine_options": engine_options,
        "pooler": {"task": "token_embed", "pooling_type": "ALL", "use_activation": False},
        "feature_dtype": "float16", "stored_tail_tokens": 64,
        "feature_convention": "final RMSNorm output; no extra L2 normalization; FP32 means rounded to FP16",
        "tail_convention": "chronological, newest last, left zero padding; valid=min(prompt_token_count,64)",
        "labels_are_generated_by_this_run": False, "historical_stop_reason_and_censoring": "unknown",
        "serving_equivalence": "pooling backbone; generation-path integration and comparison still required",
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "versions": {name: version(name) for name in ("vllm", "torch", "transformers", "numpy", "sentencepiece")},
        "code_sha256": {name: file_sha256(Path(__file__).parent / name)
                        for name in ("extract_vicuna_features.py", "vicuna_shards.py", "prepare_vicuna_dataset.py", "export_vicuna_lmsys.py")},
    }
    shards = FeatureShards(args.output, manifest)
    if shards.next_job > source["counts"]["conversations"] or shards.completed_rows > source["rows"]:
        raise ValueError("Checkpoint cursor exceeds prepared input")
    if shards.next_job == source["counts"]["conversations"]:
        if shards.completed_rows != source["rows"]:
            raise ValueError("Completed row count differs from prepared input")
        if not (args.output / "summary.json").exists():
            write_json(args.output / "summary.json", {
                "completed_conversations": shards.next_job, "completed_examples": shards.completed_rows,
                "timing": "unavailable; recovered complete shards after interrupted summary write",
                "generated_tokens": 0,
            })
        print(f"Already complete: {shards.completed_rows} rows", flush=True)
        return
    bytes_remaining = (source["rows"] - shards.completed_rows) * 68 * source["hidden_size"] * 2
    free = shutil.disk_usage(args.output).free
    if free < bytes_remaining + max(bytes_remaining // 100, 2**30):
        raise OSError(f"Need {bytes_remaining / 2**30:.1f} GiB for remaining features plus working space; "
                      f"filesystem reports {free / 2**30:.1f} GiB free")

    started = time.perf_counter()
    llm = LLM(**engine_options, pooler_config=PoolerConfig(**manifest["pooler"]))
    audit = llm.collective_rpc("inspect_prefill_model")
    if any(item["parameter_dtypes"] != ["torch.float16"] for item in audit):
        raise ValueError(f"Unexpected parameter dtype: {audit}")
    write_json(args.output / "model_audit.json", audit)
    if not (args.output / "causal_check.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(source["model"], revision=source["model_revision"],
                                                use_fast=False, legacy=True)
        checks = validate_causality(llm, tokenizer, source["context_limit"])
        write_json(args.output / "causal_check.json", checks)
        print(json.dumps(checks, indent=2), flush=True)
    setup_seconds = time.perf_counter() - started
    start_job, start_rows = shards.next_job, shards.completed_rows
    next_job = start_job
    rows, features = [], []
    started = time.perf_counter()
    with (args.input / "inputs.jsonl").open() as stream:
        jobs = (json.loads(line) for line in islice(stream, start_job, None))
        while batch := list(islice(jobs, args.batch_size)):
            for job, hidden in zip(batch, encode(llm, batch)):
                if hidden.shape != (len(job["input_ids"]), source["hidden_size"]):
                    raise ValueError(f"Unexpected hidden shape {hidden.shape}")
                for row in job["rows"]:
                    features.append(prefix_features(hidden, row["prompt_token_count"]))
                    rows.append(row)
                next_job += 1
            if len(rows) >= 256:
                shards.commit(rows, features, next_job)
                rows, features = [], []
        if rows:
            shards.commit(rows, features, next_job)
    elapsed = time.perf_counter() - started
    if shards.next_job != source["counts"]["conversations"] or shards.completed_rows != source["rows"]:
        raise ValueError("Completed conversation or row count differs from prepared input")
    added_rows = shards.completed_rows - start_rows
    write_json(args.output / "summary.json", {
        "completed_conversations": shards.next_job, "completed_examples": shards.completed_rows,
        "this_run_conversations": shards.next_job - start_job, "this_run_examples": added_rows,
        "setup_and_validation_seconds": setup_seconds, "extraction_and_save_seconds": elapsed,
        "examples_per_second": added_rows / elapsed, "conversations_per_second": (next_job - start_job) / elapsed,
        "label_source": "recorded text, not generated", "generated_tokens": 0,
    })
    print((args.output / "summary.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
