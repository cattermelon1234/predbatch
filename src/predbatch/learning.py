"""Optional frozen-transformer activation collection and a CPU-trainable MLP.

Imports of PyTorch/Transformers stay inside commands. The simulator does not
depend on either library. This first collector uses greedy decoding only.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import struct
import sys
from pathlib import Path

from predbatch.catalog import Catalog
from predbatch.io import atomic_text, write_json
from predbatch.schema import Prompt


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "install predbatch[learn] for activation collection and head training"
        ) from exc
    return torch


def collect(args) -> dict:
    torch = _torch()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install predbatch[learn] for activation collection") from exc
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if args.max_output < 1 or args.checkpoint_stride < 1 or args.limit < 1:
        raise ValueError("collection limits and checkpoint stride must be positive")
    layers = [int(layer) for layer in args.layers.split(",")]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False
    )
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.dtype
    ]
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, torch_dtype=dtype, trust_remote_code=False
        )
        .to(args.device)
        .eval()
    )
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    output.mkdir(parents=True)
    features = sqlite3.connect(output / "features.sqlite")
    features.executescript("""
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE features (
            prompt_id TEXT NOT NULL, position INTEGER NOT NULL, split TEXT NOT NULL,
            remaining INTEGER NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(prompt_id, position)
        );
        CREATE INDEX features_split ON features(split);
    """)
    metadata = {
        "schema_version": 1,
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "layers": layers,
        "dtype": args.dtype,
        "decoding": "greedy",
        "max_output_tokens": args.max_output,
        "checkpoint_stride": args.checkpoint_stride,
        "feature_definition": "concatenated selected last-position hidden states, log1p(input_length), log1p(generated_tokens)",
        "output_counting": "includes terminating EOS token if emitted; cap-limited served lengths are exact",
        "complete": False,
    }
    count = rows = 0
    try:
        with (
            Catalog(args.catalog) as source,
            Catalog(output / "catalog.sqlite", create=True) as target,
        ):
            source_metadata = source.metadata()
            target.set_metadata("source_catalog", source_metadata)
            metadata["source_catalog"] = source_metadata
            ids = source.ids(None if args.split == "all" else args.split)
            rng = random.Random(args.seed)
            rng.shuffle(ids)
            for prompt_id in ids[: args.limit]:
                prompt = source.get(prompt_id)
                messages = prompt.metadata.get("messages")
                if messages is not None:
                    retokenized = tuple(
                        tokenizer.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True
                        )
                    )
                    if retokenized != prompt.prompt_token_ids:
                        raise ValueError(
                            "collector tokenizer/chat template differs from prepared catalog; prepare again with the target model tokenizer"
                        )
                else:
                    preparation = source_metadata.get("preparation", {})
                    if preparation.get("source_kind") == "synthetic":
                        raise ValueError(
                            "synthetic demo token IDs are not inputs for real model collection"
                        )
                    if preparation.get("tokenizer") != args.model:
                        raise ValueError(
                            "pretokenized catalog must record the target tokenizer in preparation metadata"
                        )
                model_context = getattr(model.config, "max_position_embeddings", None)
                if model_context and len(prompt.prompt_token_ids) + args.max_output > model_context:
                    raise ValueError(
                        f"prompt {prompt_id} plus output budget exceeds model context limit"
                    )
                inputs = torch.tensor([prompt.prompt_token_ids], device=args.device)
                past = None
                generated = []
                checkpoints = []
                with torch.inference_mode():
                    for position in range(args.max_output):
                        result = model(
                            input_ids=inputs,
                            past_key_values=past,
                            use_cache=True,
                            output_hidden_states=position % args.checkpoint_stride == 0,
                        )
                        if position % args.checkpoint_stride == 0:
                            vectors = [
                                result.hidden_states[layer][0, -1].float().cpu().tolist()
                                for layer in layers
                            ]
                            vector = [value for values in vectors for value in values]
                            vector.extend(
                                (math.log1p(len(prompt.prompt_token_ids)), math.log1p(position))
                            )
                            checkpoints.append((position, vector))
                        token = int(result.logits[0, -1].argmax().item())
                        generated.append(token)
                        past = result.past_key_values
                        if token in eos_ids:
                            break
                        inputs = torch.tensor([[token]], device=args.device)
                reason = "eos" if generated[-1] in eos_ids else "length"
                generated_prompt = Prompt(
                    prompt.prompt_id,
                    prompt.prompt_token_ids,
                    len(generated),
                    tuple(generated),
                    prompt.split,
                    prompt.conversation_id,
                    "target_model_greedy",
                    {
                        **prompt.metadata,
                        "target_model": args.model,
                        "finish_reason": reason,
                        "natural_eos_censored": reason == "length",
                        "max_output_tokens": args.max_output,
                    },
                )
                target.add(generated_prompt)
                for position, vector in checkpoints:
                    dimension = len(vector)
                    metadata["input_dimension"] = dimension
                    blob = struct.pack(f"<{dimension}f", *vector)
                    features.execute(
                        "INSERT INTO features VALUES (?, ?, ?, ?, ?)",
                        (prompt_id, position, prompt.split, len(generated) - position, blob),
                    )
                    rows += 1
                count += 1
                features.commit()
                target.commit()
                if count % 10 == 0:
                    print(f"Collected {count} prompts, {rows} checkpoints", file=sys.stderr)
            if not count:
                raise ValueError("selected catalog split is empty")
            metadata.update(complete=True, prompts=count, checkpoints=rows)
            target.set_metadata("generation", metadata)
            target.commit()
    finally:
        for key, value in metadata.items():
            features.execute(
                "INSERT OR REPLACE INTO metadata VALUES (?, ?)", (key, json.dumps(value))
            )
        features.commit()
        features.close()
        write_json(output / "collection.json", metadata)
    return metadata


def _network(torch, dimension: int, width: int):
    return torch.nn.Sequential(
        torch.nn.LayerNorm(dimension),
        torch.nn.Linear(dimension, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, 1),
    )


def _feature_metadata(db) -> dict:
    metadata = {key: json.loads(value) for key, value in db.execute("SELECT * FROM metadata")}
    if metadata.get("schema_version") != 1 or not metadata.get("complete"):
        raise ValueError("feature collection is incomplete or uses an unsupported schema")
    return metadata


def _vector(torch, blob, dimension):
    return torch.tensor(struct.unpack(f"<{dimension}f", blob), dtype=torch.float32)


def train(args) -> dict:
    torch = _torch()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.width < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        raise ValueError("training hyperparameters must be positive and finite")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    db = sqlite3.connect(Path(args.features).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        metadata = _feature_metadata(db)
        dimension = metadata["input_dimension"]
        ids = [
            r[0]
            for r in db.execute("SELECT rowid FROM features WHERE split='train' ORDER BY rowid")
        ]
        validation = [
            r[0]
            for r in db.execute(
                "SELECT rowid FROM features WHERE split='validation' ORDER BY rowid"
            )
        ]
        if not ids or not validation:
            raise ValueError(
                "training requires nonempty train and validation splits; collect more prompts"
            )
        counts = dict(
            db.execute(
                "SELECT prompt_id, COUNT(*) FROM features WHERE split='train' GROUP BY prompt_id"
            )
        )
        model = _network(torch, dimension, args.width)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        history = []
        best = float("inf")
        best_state = None
        max_log = math.log1p(metadata["max_output_tokens"])

        def fetch(row_ids):
            rows = [
                db.execute(
                    "SELECT prompt_id, remaining, vector FROM features WHERE rowid=?", (row_id,)
                ).fetchone()
                for row_id in row_ids
            ]
            x = torch.stack([_vector(torch, row[2], dimension) for row in rows])
            y = torch.tensor([row[1] for row in rows], dtype=torch.float32)
            return rows, x, y

        for epoch in range(args.epochs):
            model.train()
            rng.shuffle(ids)
            total_loss = 0.0
            for offset in range(0, len(ids), args.batch_size):
                rows, x, y = fetch(ids[offset : offset + args.batch_size])
                weights = torch.tensor([1 / counts[row[0]] for row in rows])
                prediction = model(x).squeeze(-1)
                losses = torch.nn.functional.huber_loss(
                    prediction, torch.log1p(y), reduction="none"
                )
                loss = (losses * weights).mean()
                if not torch.isfinite(loss):
                    raise ValueError(
                        "nonfinite training loss; inspect feature values and learning rate"
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(rows)
            model.eval()
            per_prompt = {}
            with torch.inference_mode():
                for offset in range(0, len(validation), args.batch_size):
                    rows, x, y = fetch(validation[offset : offset + args.batch_size])
                    prediction = model(x).squeeze(-1).clamp(0, max_log).expm1()
                    for row, error in zip(rows, (prediction - y).abs().tolist(), strict=True):
                        total, count = per_prompt.get(row[0], (0.0, 0))
                        per_prompt[row[0]] = (total + error, count + 1)
            mae = sum(total / count for total, count in per_prompt.values()) / len(per_prompt)
            if not math.isfinite(mae):
                raise ValueError("nonfinite validation error")
            history.append(
                {
                    "epoch": epoch + 1,
                    "weighted_log_huber": total_loss / len(ids),
                    "validation_request_weighted_mae_tokens": mae,
                }
            )
            print(f"Epoch {epoch + 1}: validation MAE {mae:.3f} tokens", file=sys.stderr)
            if mae < best:
                best = mae
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
        output.mkdir(parents=True)
        torch.save(
            {
                "state_dict": best_state,
                "dimension": dimension,
                "width": args.width,
                "feature_metadata": metadata,
            },
            output / "head.pt",
        )
        report = {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "width": args.width,
            "learning_rate": args.learning_rate,
            "best_validation_mae_tokens": best,
            "history": history,
            "feature_metadata": metadata,
        }
        write_json(output / "training.json", report)
        return report
    finally:
        db.close()


def predict(args) -> dict:
    if Path(args.output).exists():
        raise FileExistsError(f"prediction file already exists: {args.output}")
    torch = _torch()
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    model = _network(torch, checkpoint["dimension"], checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    db = sqlite3.connect(Path(args.features).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        metadata = _feature_metadata(db)
        if not db.execute("SELECT 1 FROM features WHERE split=? LIMIT 1", (args.split,)).fetchone():
            raise ValueError("selected feature split is empty")
        for key in ("model", "resolved_revision", "layers", "input_dimension", "max_output_tokens"):
            if metadata.get(key) != checkpoint["feature_metadata"].get(key):
                raise ValueError(f"head and features disagree on {key}")
        maximum = math.log1p(metadata["max_output_tokens"])
        errors = []
        with atomic_text(args.output) as stream, torch.inference_mode():
            for prompt_id, position, target, blob in db.execute(
                "SELECT prompt_id, position, remaining, vector FROM features WHERE split=? ORDER BY prompt_id, position",
                (args.split,),
            ):
                value = (
                    model(_vector(torch, blob, checkpoint["dimension"]).unsqueeze(0))
                    .squeeze()
                    .clamp(0, maximum)
                    .expm1()
                    .item()
                )
                stream.write(
                    json.dumps(
                        {
                            "prompt_id": prompt_id,
                            "generated_tokens": position,
                            "remaining_tokens": value,
                        }
                    )
                    + "\n"
                )
                errors.append(abs(value - target))
        if not errors:
            raise ValueError("selected feature split is empty")
        report = {
            "checkpoints": len(errors),
            "checkpoint_mae_tokens": sum(errors) / len(errors),
            "split": args.split,
            "feature_metadata": metadata,
        }
        write_json(str(args.output) + ".meta.json", report)
        return report
    finally:
        db.close()
