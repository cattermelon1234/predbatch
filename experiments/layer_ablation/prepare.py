"""Select the same conversations and labels used by the existing predictor."""

import argparse
import csv
import heapq
import json
import os
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_vicuna_dataset import CONTEXT, pack_turns
from scripts.build_vicuna_dataset import PREPARED_SCHEMA as ORIGINAL_SCHEMA
from scripts.export_vicuna_lmsys import (
    DATASET,
    DATASET_REVISION,
    MODEL,
    MODEL_REVISION,
    SOURCE_FILTER,
    conversation_turns,
    matches_source,
    prompt_token_hash,
    split_for,
)

from .common import (
    PREPARED_SCHEMA,
    file_sha256,
    rank_key,
    read_jobs,
    read_json,
    write_json,
    write_rows,
)


def discover(roots):
    """Find supported local artifacts without traversing caches or environments."""
    found = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        manifests = []
        for folder, directories, files in os.walk(root):
            directories[:] = sorted(
                name
                for name in directories
                if not name.startswith(".")
                and name not in {"hf-home", "uv-cache", "uv-python", "third_party"}
            )
            if "manifest.json" in files:
                manifests.append(Path(folder) / "manifest.json")
        for path in sorted(manifests):
            if not path.is_file():
                continue
            try:
                manifest = read_json(path)
            except (ValueError, OSError):
                continue
            schema = manifest.get("schema")
            if schema == ORIGINAL_SCHEMA and (path.parent / "inputs.jsonl").is_file():
                found.append(("prepared", path.parent))
            elif schema in {"predbatch.vicuna.last-token.v1", "predbatch.vicuna.hidden-states.v1"}:
                found.append(("labels", path.parent))
    return list(dict.fromkeys(found))


def check_source(manifest):
    for key, expected in (
        ("model", MODEL),
        ("model_revision", MODEL_REVISION),
        ("dataset", DATASET),
        ("dataset_revision", DATASET_REVISION),
    ):
        if manifest.get(key) != expected:
            raise ValueError(f"Source {key} differs from the existing training contract")
    if manifest.get("source_filter") != SOURCE_FILTER:
        raise ValueError("Source must contain English vicuna-13b conversations")


def select_jobs(jobs, counts, seed):
    """Bounded deterministic sampling by conversation, preserving original holdout membership."""
    capacities = {"train": counts["train"], "validation": counts["validation"] + counts["test"]}
    heaps = {name: [] for name in capacities}
    seen = set()
    for job in jobs:
        rows = job["rows"]
        if not rows:
            continue
        identifier, split = str(rows[0]["conversation_id"]), rows[0]["split"]
        if split not in heaps:
            continue
        if identifier in seen or any(
            str(row["conversation_id"]) != identifier or row["split"] != split for row in rows
        ):
            raise ValueError("Duplicate conversation or inconsistent original split")
        seen.add(identifier)
        item = (-int(rank_key(identifier, seed), 16), identifier, job)
        heap = heaps[split]
        if len(heap) < capacities[split]:
            heapq.heappush(heap, item)
        elif item[:2] > heap[0][:2]:
            heapq.heapreplace(heap, item)
    for split, heap in heaps.items():
        if len(heap) < capacities[split]:
            raise ValueError(
                f"Need {capacities[split]} {split} conversations; found {len(heap)}. "
                "Use a smaller --conversations count or a larger source."
            )
    selected = []
    for original_split, heap in heaps.items():
        ordered = sorted(
            (item[2] for item in heap),
            key=lambda job: rank_key(job["rows"][0]["conversation_id"], seed),
        )
        for index, job in enumerate(ordered):
            split = (
                "train"
                if original_split == "train"
                else ("validation" if index < counts["validation"] else "test")
            )
            selected.append(
                {
                    "input_ids": job.get("input_ids"),
                    "rows": [
                        {
                            **row,
                            "conversation_id": str(row["conversation_id"]),
                            "source_split": original_split,
                            "split": split,
                        }
                        for row in job["rows"]
                    ],
                }
            )
    return selected


def source_label_jobs(directory, manifest):
    for split in ("train", "validation"):
        with (directory / manifest["splits"][split]["labels"]).open(newline="") as stream:
            for _, group in groupby(csv.DictReader(stream), key=lambda row: row["conversation_id"]):
                rows = list(group)
                for row in rows:
                    for key in ("message_index", "prompt_token_count", "response_token_count"):
                        row[key] = int(row[key])
                    row["split"] = split
                yield {"rows": sorted(rows, key=lambda row: row["message_index"])}


def build_job(record, tokenizer, conversation_factory):
    if not matches_source(record):
        return None
    turns = list(conversation_turns(record, tokenizer, conversation_factory))
    if not turns or not turns[0][2]:
        return None
    split = split_for(prompt_token_hash(turns[0][2]))
    if split == "test":
        return None
    turns = [turn for turn in turns if 0 < len(turn[2]) <= CONTEXT]
    if not turns:
        return None
    return {
        "input_ids": pack_turns(turns),
        "rows": [
            {
                "conversation_id": record["conversation_id"],
                "message_index": index,
                "split": split,
                "prompt_token_count": len(ids),
                "response_token_count": len(tokenizer.encode(reply, add_special_tokens=False)),
            }
            for index, _, ids, reply in turns
        ],
    }


def recover_jobs(selected, records, tokenizer, conversation_factory):
    wanted = {job["rows"][0]["conversation_id"]: job for job in selected}
    recovered = {}
    for record in records:
        identifier = record["conversation_id"]
        if identifier not in wanted:
            continue
        original = build_job(record, tokenizer, conversation_factory)
        if original is None:
            raise ValueError(f"Selected conversation no longer matches preparation: {identifier}")
        by_index = {row["message_index"]: row for row in original["rows"]}
        for row in wanted[identifier]["rows"]:
            expected = by_index.get(row["message_index"], {})
            if any(
                expected.get(key) != row[key]
                for key in ("prompt_token_count", "response_token_count")
            ):
                raise ValueError(f"Retokenized labels/boundaries differ for {identifier}")
        recovered[identifier] = {**wanted[identifier], "input_ids": original["input_ids"]}
        if len(recovered) == len(wanted):
            return [recovered[job["rows"][0]["conversation_id"]] for job in selected]
    raise ValueError(f"Could not recover {len(wanted) - len(recovered)} selected conversations")


def save_subset(output, selected, provenance, seed, hidden_size=5120):
    if output.exists():
        raise FileExistsError(f"Choose a new prepared output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)
        rows, seen = [], set()
        with (staging / "inputs.jsonl").open("w") as stream:
            for job in selected:
                ids = job["input_ids"]
                if not ids or len(ids) > CONTEXT:
                    raise ValueError("Invalid prepared input token sequence")
                for row in job["rows"]:
                    key = (row["conversation_id"], row["message_index"])
                    if key in seen or not 0 < row["prompt_token_count"] <= len(ids):
                        raise ValueError("Duplicate example or invalid prompt boundary")
                    if row["response_token_count"] < 0:
                        raise ValueError("Negative response length")
                    seen.add(key)
                    rows.append(row)
                stream.write(json.dumps(job) + "\n")
        write_rows(staging / "rows.csv", rows)
        write_json(
            staging / "manifest.json",
            {
                "schema": PREPARED_SCHEMA,
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "dataset": DATASET,
                "dataset_revision": DATASET_REVISION,
                "source_filter": SOURCE_FILTER,
                "hidden_size": hidden_size,
                "context": CONTEXT,
                "seed": seed,
                "source": provenance,
                "conversations": dict(Counter(job["rows"][0]["split"] for job in selected)),
                "rows": dict(Counter(row["split"] for row in rows)),
                "label": "Recorded reply retokenized without added BOS or EOS; not generated length",
                "split_policy": "Original train retained; original validation sampled into disjoint "
                "experiment validation/test. Every head is trained from scratch.",
                "files": {
                    name: file_sha256(staging / name) for name in ("inputs.jsonl", "rows.csv")
                },
            },
        )
        staging.rename(output)


def hf_dependencies():
    from datasets import load_dataset
    from fastchat.conversation import get_conv_template
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=MODEL_REVISION, use_fast=False, legacy=True
    )
    records = load_dataset(DATASET, revision=DATASET_REVISION, split="train", streaming=True)
    return records, tokenizer, lambda: get_conv_template("vicuna_v1.1")


def prepare_subset(output, conversations, seed, prepared=None, source_data=None, fresh=False):
    if conversations < 10:
        raise ValueError("Use at least 10 conversations to populate all three experiment splits")
    heldout = max(1, conversations // 10)
    counts = {"train": conversations - 2 * heldout, "validation": heldout, "test": heldout}
    hidden_size = 5120
    if prepared is not None:
        manifest = read_json(prepared / "manifest.json")
        if manifest.get("schema") != ORIGINAL_SCHEMA:
            raise ValueError("Use inputs prepared by scripts.build_vicuna_dataset")
        check_source(manifest)
        hidden_size = manifest["hidden_size"]
        if file_sha256(prepared / "inputs.jsonl") != manifest["inputs_sha256"]:
            raise ValueError("Original prepared inputs changed")
        selected = select_jobs(read_jobs(prepared), counts, seed)
        provenance = {
            "mode": "existing_prepared",
            "path": str(prepared.resolve()),
            "manifest_sha256": file_sha256(prepared / "manifest.json"),
        }
    elif source_data is not None:
        manifest = read_json(source_data / "manifest.json")
        check_source(manifest)
        hidden_size = manifest["hidden_size"]
        selected = select_jobs(source_label_jobs(source_data, manifest), counts, seed)
        records, tokenizer, factory = hf_dependencies()
        selected = recover_jobs(selected, records, tokenizer, factory)
        provenance = {
            "mode": "existing_labels_recovered",
            "path": str(source_data.resolve()),
            "manifest_sha256": file_sha256(source_data / "manifest.json"),
            "labels_sha256": {
                name: file_sha256(source_data / manifest["splits"][name]["labels"])
                for name in ("train", "validation")
            },
        }
    elif fresh:
        records, tokenizer, factory = hf_dependencies()
        pools = {"train": [], "validation": []}
        needed = {"train": counts["train"], "validation": 2 * heldout}
        for record in records.shuffle(seed=seed, buffer_size=1000):
            job = build_job(record, tokenizer, factory)
            if job is not None:
                split = job["rows"][0]["split"]
                if len(pools[split]) < needed[split]:
                    pools[split].append(job)
            if all(len(pools[name]) == needed[name] for name in pools):
                break
        selected = select_jobs((job for pool in pools.values() for job in pool), counts, seed)
        provenance = {"mode": "fresh_hf", "sampling": "seeded streaming shuffle, buffer 1000"}
    else:
        candidates = discover([Path("data")])
        candidates.sort(key=lambda item: item[0] != "prepared")
        if not candidates:
            raise ValueError(
                "No supported original training artifacts found under data/. "
                "Pass --prepared PATH or --source-data PATH on the shared disk. "
                "Use --fresh --conversations 100 only for a new HF pilot."
            )
        kind, path = candidates[0]
        print(f"Reusing {kind}: {path}", flush=True)
        return prepare_subset(
            output,
            conversations,
            seed,
            prepared=path if kind == "prepared" else None,
            source_data=path if kind == "labels" else None,
        )
    save_subset(output, selected, provenance, seed, hidden_size)
    print(json.dumps(read_json(output / "manifest.json"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", type=Path, nargs="+", metavar="ROOT")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prepared", type=Path, help="Existing training inputs.jsonl directory")
    source.add_argument(
        "--source-data", type=Path, help="Existing training feature/label directory"
    )
    source.add_argument("--fresh", action="store_true", help="Explicitly sample new pinned HF data")
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/layer_ablation/artifacts/prepared")
    )
    parser.add_argument("--conversations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.discover:
        for kind, path in discover(args.discover):
            print(f"{kind}\t{path}")
        return
    prepare_subset(
        args.output, args.conversations, args.seed, args.prepared, args.source_data, args.fresh
    )


if __name__ == "__main__":
    main()
