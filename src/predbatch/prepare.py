"""Streaming LMSYS first-turn preparation; Hugging Face imports are optional."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from predbatch.catalog import Catalog
from predbatch.io import read_jsonl
from predbatch.schema import Prompt


def split_for(key: str, seed: int) -> str:
    value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) / 2**64
    return "train" if value < 0.8 else "validation" if value < 0.9 else "test"


def first_pair(row: dict) -> tuple[list[dict], str] | None:
    """Keep complete system/user messages leading to the first assistant reply."""
    messages = []
    seen_user = False
    for message in row.get("conversation", row.get("messages", [])):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str) or role not in {"system", "user", "assistant"}:
            return None
        if role == "assistant":
            return (messages, content) if seen_user and content.strip() else None
        seen_user |= role == "user"
        messages.append({"role": role, "content": content})
    return None


def prepare_rows(
    rows: Iterable[dict],
    output: str | Path,
    *,
    tokenizer=None,
    metadata: dict | None = None,
    seed: int = 42,
    limit: int | None = None,
    max_context: int = 8192,
    language: str | None = None,
) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to replace catalog: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".catalog-", dir=output.parent)
    os.close(fd)
    os.unlink(temporary)
    stats = Counter()
    try:
        with Catalog(temporary, create=True) as catalog:
            catalog.set_metadata(
                "preparation",
                {
                    "seed": seed,
                    "max_context": max_context,
                    "language": language,
                    "turn_selection": "first_assistant_reply",
                    **(metadata or {}),
                },
            )
            for index, row in enumerate(rows):
                if limit is not None and stats["accepted"] >= limit:
                    break
                stats["seen"] += 1
                if language and row.get("language") != language:
                    stats["language_filtered"] += 1
                    continue
                messages = None
                if "prompt_token_ids" in row:
                    inputs = tuple(row["prompt_token_ids"])
                    outputs = tuple(row.get("output_token_ids", ()))
                    length = row.get("output_length", len(outputs))
                    source = row.get("output_length_source", "provided")
                else:
                    if tokenizer is None:
                        raise ValueError(
                            "raw conversations require --tokenizer; pretokenized rows do not"
                        )
                    pair = first_pair(row)
                    if pair is None:
                        stats["invalid_conversation"] += 1
                        continue
                    messages, response = pair
                    inputs = tuple(
                        tokenizer.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True
                        )
                    )
                    outputs = tuple(tokenizer.encode(response, add_special_tokens=False))
                    length = len(outputs)
                    source = "historical_lmsys_response"
                if not inputs or length < 1:
                    stats["empty"] += 1
                    continue
                if len(inputs) + length > max_context:
                    stats["context_filtered"] += 1
                    continue
                token_hash = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
                conversation_id = str(row.get("conversation_id", row.get("prompt_id", index)))
                prompt_id = str(row.get("prompt_id", f"{conversation_id}:0"))
                prompt = Prompt(
                    prompt_id,
                    inputs,
                    length,
                    outputs,
                    split_for(token_hash, seed),
                    conversation_id,
                    source,
                    {
                        "messages": messages,
                        "source_model": row.get("model"),
                        "language": row.get("language"),
                    },
                )
                if catalog.add(prompt):
                    stats["accepted"] += 1
                else:
                    stats["duplicates"] += 1
                if stats["seen"] % 1000 == 0:
                    catalog.commit()
                    print(
                        f"Prepared {stats['accepted']} unique prompts from {stats['seen']} records",
                        file=sys.stderr,
                    )
            if not stats["accepted"]:
                raise ValueError("no usable prompts; check format, language, and context limit")
            catalog.set_metadata("statistics", dict(stats))
            catalog.commit()
            stats["accepted"] = sum(catalog.counts().values())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return dict(stats)


def prepare_huggingface(args) -> dict:
    tokenizer = None
    tokenizer_metadata = {}
    if args.tokenizer:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install predbatch[data] for Hugging Face preparation") from exc
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer, revision=args.tokenizer_revision, trust_remote_code=False
        )
        tokenizer_metadata = {
            "tokenizer": args.tokenizer,
            "tokenizer_revision": args.tokenizer_revision,
            "resolved_tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
            "chat_template": tokenizer.chat_template,
        }
    if args.input:
        rows = read_jsonl(args.input)
        metadata = {"source": str(args.input), "source_kind": "local_jsonl"}
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("install predbatch[data] for Hugging Face preparation") from exc
        rows = load_dataset(
            args.dataset, split="train", streaming=True, revision=args.dataset_revision
        )
        metadata = {
            "source": args.dataset,
            "dataset_revision": args.dataset_revision,
            "source_kind": "huggingface_streaming",
        }
    return prepare_rows(
        rows,
        args.output,
        tokenizer=tokenizer,
        metadata={**metadata, **tokenizer_metadata},
        seed=args.seed,
        limit=args.limit,
        max_context=args.max_context,
        language=args.language,
    )


def synthetic_catalog(output: str | Path, count: int, seed: int = 42) -> None:
    if count < 1:
        raise ValueError("synthetic prompt count must be positive")
    rng = random.Random(seed)
    with Catalog(output, create=True) as catalog:
        catalog.set_metadata("preparation", {"source_kind": "synthetic", "seed": seed})
        for i in range(count):
            # Shared system/document prefixes, plus request-specific suffixes.
            group = i % 4
            shared = tuple(range(1000 + group * 128, 1064 + group * 128))
            suffix = (100_000 + i,) + tuple(
                rng.randrange(100, 900) for _ in range(rng.randrange(4, 96))
            )
            length = max(1, min(768, int(rng.lognormvariate(4, 1))))
            outputs = tuple(rng.randrange(200_000, 210_000) for _ in range(length))
            catalog.add(
                Prompt(
                    f"p{i:06d}", shared + suffix, length, outputs, "test", f"c{i:06d}", "synthetic"
                )
            )
        catalog.commit()
