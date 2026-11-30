"""Prepare fixed, Vicuna-formatted LMSYS prompts for Python `vllm bench serve`.

Hugging Face and FastChat imports are lazy: pure export logic can be tested
without downloading a dataset, tokenizer, or language-model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from typing import TextIO

MODEL = "lmsys/vicuna-13b-v1.5"
MODEL_REVISION = "c8327bf999adbd2efe2e75f6509fa01436100dc2"
DATASET = "lmsys/lmsys-chat-1m"
DATASET_REVISION = "200748d9d3cddcc9d782887541057aca0b18c5da"
SOURCE_FILTER = {"language": "English", "model": "vicuna-13b"}
SPLIT_SEED = 42


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            yield stream
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    with atomic_text(path) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def matches_source(row: dict) -> bool:
    return all(row.get(field) == value for field, value in SOURCE_FILTER.items())


def conversation_turns(row: dict, tokenizer, conversation_factory: Callable) -> Iterator:
    """Yield each answered user turn with its prefix, token IDs, and recorded reply."""
    messages = row.get("conversation", row.get("messages", []))
    first_user = 0
    while first_user < len(messages) and messages[first_user].get("role") == "system":
        first_user += 1
    for index, message in enumerate(messages):
        content = message.get("content")
        role = "assistant" if (index - first_user) % 2 else "user"
        if not isinstance(content, str) or not content.strip():
            return
        if index >= first_user and message.get("role") != role:
            return
    for index in range(first_user, len(messages) - 1, 2):
        prompt = render_prompt(messages[: index + 1], conversation_factory)
        token_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
        yield index, prompt, token_ids, messages[index + 1]["content"]


def prompt_token_hash(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()


def split_for(key: str, seed: int = SPLIT_SEED) -> str:
    value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) / 2**64
    return "train" if value < 0.8 else "validation" if value < 0.9 else "test"


def render_prompt(messages: list[dict], conversation_factory: Callable) -> str:
    conversation = conversation_factory()
    systems = [message["content"] for message in messages if message["role"] == "system"]
    if systems:
        conversation.set_system_message("\n\n".join(systems))
    roles = dict(zip(("user", "assistant"), conversation.roles, strict=True))
    for message in messages:
        if message["role"] in roles:
            conversation.append_message(roles[message["role"]], message["content"])
    conversation.append_message(conversation.roles[1], None)
    return conversation.get_prompt()


def export_rows(
    rows: Iterable[dict],
    output: Path,
    *,
    tokenizer,
    conversation_factory: Callable,
    count: int = 1000,
    max_context: int = 4096,
    output_budget: int = 512,
    split: str = "test",
    provenance: dict | None = None,
) -> dict:
    if count < 1 or output_budget < 1 or max_context <= output_budget:
        raise ValueError(
            "count and output budget must be positive; context must exceed output budget"
        )
    if split not in {"train", "validation", "test", "all"}:
        raise ValueError("invalid benchmark split")
    metadata_path = Path(str(output) + ".meta.json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"output or metadata already exists: {output}")

    counters = Counter()
    seen = set()
    lengths = []
    with atomic_text(output) as stream:
        for row in rows:
            counters["records_scanned"] += 1
            if counters["records_scanned"] % 1000 == 0:
                print(
                    f"Scanned {counters['records_scanned']} records; selected {counters['accepted']} prompts",
                    file=sys.stderr,
                )
            if not matches_source(row):
                counters["source_filtered"] += 1
                continue
            turns = conversation_turns(row, tokenizer, conversation_factory)
            first = next(turns, None)
            if first is None or not first[2]:
                counters["invalid_conversation"] += 1
                continue
            assigned_split = split_for(prompt_token_hash(first[2]))
            if split != "all" and assigned_split != split:
                counters["split_filtered"] += 1
                continue
            conversation_id = str(row.get("conversation_id", counters["records_scanned"] - 1))
            for index, prompt, token_ids, _ in chain((first,), turns):
                if not token_ids:
                    counters["empty_input"] += 1
                    continue
                if len(token_ids) + output_budget > max_context:
                    counters["context_filtered"] += 1
                    continue
                digest = prompt_token_hash(token_ids)
                if digest in seen:
                    counters["duplicates"] += 1
                    continue
                seen.add(digest)
                stream.write(
                    json.dumps(
                        {
                            "prompt": prompt,
                            "prompt_id": f"{conversation_id}:{index}",
                            "conversation_id": conversation_id,
                            "input_tokens": len(token_ids),
                            "split": assigned_split,
                            "prompt_token_sha256": digest,
                        }
                    )
                    + "\n"
                )
                lengths.append(len(token_ids))
                counters["accepted"] += 1
                if counters["accepted"] >= count:
                    break
            if counters["accepted"] >= count:
                break
        if not lengths:
            raise ValueError(
                "no eligible prompts; inspect split, input format, and context settings"
            )

    metadata = {
        **(provenance or {}),
        "schema_version": 2,
        "format": "vllm_custom_jsonl",
        "source_filter": SOURCE_FILTER,
        "turn_selection": "any_answered_user_turn",
        "template": "FastChat vicuna_v1.1 (used for Vicuna v1.5)",
        "benchmark_split": split,
        "split_seed": SPLIT_SEED,
        "requested_count": count,
        "max_context": max_context,
        "output_budget": output_budget,
        "statistics": dict(counters),
        "input_tokens": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": sum(lengths) / len(lengths),
        },
        "prompts_sha256": file_sha256(output),
    }
    write_json(metadata_path, metadata)
    return metadata


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="test")
    parser.add_argument(
        "--seed", type=int, default=42, help="Shuffle seed; split assignments use 42"
    )
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--output-budget", type=int, default=512)
    args = parser.parse_args(argv)
    if (
        args.count < 1
        or args.shuffle_buffer < 1
        or args.output_budget < 1
        or args.max_context <= args.output_budget
    ):
        parser.error("count/buffer/budget must be positive; context must exceed output budget")
    if args.output.exists() or Path(str(args.output) + ".meta.json").exists():
        parser.error("output already exists; use a new path")
    try:
        from datasets import load_dataset
        from fastchat.conversation import get_conv_template
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer
    except ImportError as exc:
        parser.exit(
            2,
            f"Missing export dependency: {exc}. Install datasets fschat transformers sentencepiece.\n",
        )

    api = HfApi()
    model_revision = api.model_info(args.model, revision=args.model_revision).sha
    dataset_revision = api.dataset_info(args.dataset, revision=args.dataset_revision).sha
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=model_revision, trust_remote_code=False, use_fast=False, legacy=True
    )
    rows = load_dataset(
        args.dataset, split="train", streaming=True, revision=dataset_revision
    ).shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    versions = {}
    for package in ("datasets", "transformers", "fschat", "huggingface-hub"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed-as-package"
    result = export_rows(
        rows,
        args.output,
        tokenizer=tokenizer,
        conversation_factory=lambda: get_conv_template("vicuna_v1.1"),
        count=args.count,
        max_context=args.max_context,
        output_budget=args.output_budget,
        split=args.split,
        provenance={
            "model": args.model,
            "model_revision": model_revision,
            "dataset": args.dataset,
            "dataset_revision": dataset_revision,
            "hf_split": "train",
            "sampling": "seeded streaming-buffer shuffle, then first eligible unique prompts",
            "shuffle_buffer": args.shuffle_buffer,
            "shuffle_seed": args.seed,
            "versions": versions,
            "export_script_sha256": file_sha256(Path(__file__)),
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
