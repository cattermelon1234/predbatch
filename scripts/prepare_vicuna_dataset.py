"""Prepare full Vicuna prompts and historical response lengths without GPU inference."""

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from .export_vicuna_lmsys import atomic_text, file_sha256, prompt_token_hash, render_prompt, split_for, write_json

MODEL = "lmsys/vicuna-13b-v1.5"
MODEL_REVISION = "c8327bf999adbd2efe2e75f6509fa01436100dc2"
DATASET = "lmsys/lmsys-chat-1m"
DATASET_REVISION = "200748d9d3cddcc9d782887541057aca0b18c5da"


def iter_source():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    options = dict(repo_type="dataset", revision=DATASET_REVISION)
    files = sorted(name for name in HfApi().list_repo_files(DATASET, **options)
                   if name.endswith(".parquet"))
    if not files:
        raise ValueError("No LMSYS Parquet files found")
    for name in files:
        path = hf_hub_download(DATASET, name, **options)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["conversation_id", "model", "language", "conversation", "redacted"]
        ):
            yield from batch.to_pylist()


def benchmark_holdout(path, tokenizer):
    if path is None:
        return set(), set()
    ids, hashes = set(), set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            ids.add(row["conversation_id"])
            hashes.add(prompt_token_hash(tokenizer.encode(row["prompt"], add_special_tokens=True)))
    if not ids:
        raise ValueError("Benchmark holdout is empty")
    return ids, hashes


def prepare_conversation(record, tokenizer, conversation_factory, context_limit, holdout):
    conversation_id = record["conversation_id"]
    messages = record["conversation"]
    first_user = 0
    while first_user < len(messages) and messages[first_user]["role"] == "system":
        first_user += 1
    if first_user == len(messages) or any(
        not isinstance(message["content"], str)
        or not message["content"].strip()
        or (i >= first_user and message["role"] != ("assistant" if (i - first_user) % 2 else "user"))
        for i, message in enumerate(messages)
    ):
        return None, [{"reason": "invalid_messages"}]

    first_ids = tokenizer.encode(render_prompt(messages[:first_user + 1], conversation_factory),
                                 add_special_tokens=True)
    group = prompt_token_hash(first_ids)
    held_out_ids, held_out_groups = holdout
    split = "test" if conversation_id in held_out_ids or group in held_out_groups else split_for(group, 42)
    rows, prefixes, exclusions = [], [], []
    for index in range(first_user, len(messages), 2):
        if index + 1 == len(messages):
            exclusions.append({"message_index": index, "reason": "no_recorded_response"})
            break
        ids = first_ids if index == first_user else tokenizer.encode(
            render_prompt(messages[:index + 1], conversation_factory), add_special_tokens=True
        )
        if len(ids) > context_limit:
            exclusions.append({"message_index": index, "reason": "prefix_exceeds_context",
                               "prompt_token_count": len(ids)})
            continue
        response_ids = tokenizer.encode(messages[index + 1]["content"], add_special_tokens=False)
        rows.append({
            "conversation_id": conversation_id, "message_index": index, "split": split,
            "prompt_token_count": len(ids), "response_token_count": len(response_ids),
            "redacted": record["redacted"],
        })
        prefixes.append(ids)

    if not rows:
        return None, exclusions
    longest = prefixes[-1]
    if any(ids != longest[:len(ids)] for ids in prefixes):
        raise ValueError(f"Packed prompt tokenization differs at a turn boundary for {conversation_id}")
    return {"input_ids": longest, "rows": rows}, exclusions


def in_pilot(conversation_id):
    digest = hashlib.sha256(f"predbatch-pilot-v1:{conversation_id}".encode()).hexdigest()
    return int(digest, 16) % 10 == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--benchmark", type=Path, help="Existing PredBatch prompt JSONL to reserve for test")
    parser.add_argument("--limit", type=int, help="Eligible conversation limit (default 5; 0 scans all)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--ten-percent-pilot", action="store_true",
        help="Scan all records and sample roughly one tenth of train and validation by conversation",
    )
    selection.add_argument(
        "--remaining-after-pilot", action="store_true",
        help="Scan all records and select train and validation conversations outside the pilot",
    )
    args = parser.parse_args()
    partitioned = args.ten_percent_pilot or args.remaining_after_pilot
    if partitioned and args.limit not in (None, 0):
        parser.error("Pilot and complement selections require a full scan")
    limit = args.limit if args.limit is not None else (0 if partitioned else 5)
    if limit < 0:
        parser.error("--limit must be nonnegative")

    from fastchat.conversation import get_conv_template
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, use_fast=False, legacy=True)
    holdout = benchmark_holdout(args.benchmark, tokenizer)
    benchmark_sha = file_sha256(args.benchmark) if args.benchmark else None
    if limit == 0 and not args.benchmark:
        print("No existing benchmark manifest supplied. Use this dataset's test split for final evaluation.", flush=True)
    counts = Counter()
    seen_ids = set()
    output = args.output
    output.mkdir(parents=True)
    with atomic_text(output / "inputs.jsonl") as inputs, atomic_text(output / "exclusions.jsonl") as exclusions:
        for record in iter_source():
            counts["scanned"] += 1
            if record["model"] != "vicuna-13b" or record["language"] != "English":
                continue
            counts["matching"] += 1
            conversation_id = record["conversation_id"]
            if not isinstance(conversation_id, str) or not conversation_id or conversation_id in seen_ids:
                raise ValueError(f"Missing or duplicate conversation ID: {conversation_id}")
            seen_ids.add(conversation_id)
            if partitioned and in_pilot(conversation_id) != args.ten_percent_pilot:
                continue
            job, skipped = prepare_conversation(
                record, tokenizer, lambda: get_conv_template("vicuna_v1.1"),
                config.max_position_embeddings, holdout,
            )
            for item in skipped:
                counts[item["reason"]] += 1
                exclusions.write(json.dumps({"conversation_id": conversation_id, **item}) + "\n")
            if job is None:
                continue
            split = job["rows"][0]["split"]
            if partitioned and split == "test":
                counts["sampled_test_excluded"] += 1
                continue
            inputs.write(json.dumps(job) + "\n")
            counts[f"{split}_conversations"] += 1
            counts["conversations"] += 1
            counts["prefill_tokens"] += len(job["input_ids"])
            for row in job["rows"]:
                counts[row["split"]] += 1
            if counts["conversations"] % 1000 == 0:
                print(dict(counts), flush=True)
            if limit and counts["conversations"] >= limit:
                break
    if not counts["conversations"] or (limit == 0 and not counts["train"]):
        raise ValueError("Prepared corpus is empty or has no training rows")
    if partitioned and not counts["validation"]:
        raise ValueError("Selection has no validation rows")
    row_count = sum(counts[split] for split in ("train", "validation", "test"))
    manifest = {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "source_filter": {"language": "English", "model": "vicuna-13b"},
        "model": MODEL, "model_revision": MODEL_REVISION,
        "historical_model_revision": "unknown",
        "template": "FastChat vicuna_v1.1",
        "tokenizer": {"use_fast": False, "legacy": True},
        "label": "recorded assistant text retokenized without added BOS/EOS",
        "split_rule": "first prompt token hash, seed 42, 80/10/10; supplied benchmark stays in test",
        "benchmark_sha256": benchmark_sha,
        "context_limit": config.max_position_embeddings, "hidden_size": config.hidden_size,
        "limit": limit, "counts": dict(counts), "rows": row_count,
        "pilot_selection": (
            "SHA256(predbatch-pilot-v1:<conversation_id>) modulo 10 equals zero; train and validation only"
            if args.ten_percent_pilot else None
        ),
        "complement_selection": (
            "SHA256(predbatch-pilot-v1:<conversation_id>) modulo 10 is nonzero; train and validation only"
            if args.remaining_after_pilot else None
        ),
        "feature_bytes": row_count * 68 * config.hidden_size * 2,
        "inputs_sha256": file_sha256(output / "inputs.jsonl"),
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name))
                        for name in ("prepare_vicuna_dataset.py", "export_vicuna_lmsys.py")},
        "versions": {name: version(name) for name in ("transformers", "fschat", "sentencepiece", "huggingface-hub", "pyarrow")},
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
