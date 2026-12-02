"""Prepare LMSYS turns and extract Vicuna hidden-state features."""

import argparse
import csv
import fcntl
import json
import shutil
from contextlib import ExitStack
from importlib.metadata import version
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .export_vicuna_lmsys import (
    DATASET,
    DATASET_REVISION,
    MODEL,
    MODEL_REVISION,
    SOURCE_FILTER,
    conversation_turns,
    file_sha256,
    matches_source,
    prompt_token_hash,
    split_for,
    write_json,
)

SPLITS = ("train", "validation")
CONTEXT = 4096
PREPARED_SCHEMA = "predbatch.vicuna.prepared.v1"
FEATURE_SCHEMA = "predbatch.vicuna.hidden-states.v1"
POOL_WINDOWS = {"mean_pool": None, "last8_pool": 8, "last32_pool": 32}
FEATURE_AXES = {"last_token": (), **dict.fromkeys(POOL_WINDOWS, ()), "last64_hidden_states": (64,)}
DEFAULT_FEATURES = ("last_token",)
FINAL_CONVENTION = "Final RMSNorm states within the prompt, without further normalization"
LABELS = (
    "conversation_id",
    "message_index",
    "split",
    "prompt_token_count",
    "response_token_count",
    "redacted",
)


def iter_source():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    options = {"repo_type": "dataset", "revision": DATASET_REVISION}
    files = sorted(
        path for path in HfApi().list_repo_files(DATASET, **options) if path.endswith(".parquet")
    )
    if not files:
        raise ValueError("No LMSYS Parquet files found")
    for name in files:
        path = hf_hub_download(DATASET, name, **options)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512,
            columns=["conversation_id", "language", "model", "conversation", "redacted"],
        ):
            yield from batch.to_pylist()


def pack_turns(turns):
    # Every stored boundary must be a token prefix of the final model input.
    longest = turns[-1][2]
    if any(ids != longest[: len(ids)] for _, _, ids, _ in turns):
        raise ValueError("Tokenization changed at a packed prompt boundary")
    return longest


def prepare(records, output, tokenizer, conversation_factory, hidden_size, limit):
    counts = dict.fromkeys(SPLITS, 0)
    seen = set()
    conversations = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)
        inputs = staging / "inputs.jsonl"
        with inputs.open("w") as stream:
            for record in records:
                if not matches_source(record):
                    continue
                conversation_id = record["conversation_id"]
                if not conversation_id or conversation_id in seen:
                    raise ValueError(f"Missing or duplicate conversation ID: {conversation_id}")
                seen.add(conversation_id)
                turns = conversation_turns(record, tokenizer, conversation_factory)
                first = next(turns, None)
                if first is None or not first[2]:
                    continue
                split = split_for(prompt_token_hash(first[2]))
                if split not in SPLITS:
                    continue
                eligible = [turn for turn in chain((first,), turns) if 0 < len(turn[2]) <= CONTEXT]
                if not eligible:
                    continue
                rows = [
                    {
                        "conversation_id": conversation_id,
                        "message_index": index,
                        "split": split,
                        "prompt_token_count": len(ids),
                        "redacted": record["redacted"],
                        "response_token_count": len(
                            tokenizer.encode(reply, add_special_tokens=False)
                        ),
                    }
                    for index, _, ids, reply in eligible
                ]
                stream.write(json.dumps({"input_ids": pack_turns(eligible), "rows": rows}) + "\n")
                counts[split] += len(rows)
                conversations += 1
                if limit and conversations >= limit:
                    break
        if not conversations:
            raise ValueError("No train or validation conversations found")
        write_json(
            staging / "manifest.json",
            {
                "schema": PREPARED_SCHEMA,
                "dataset": DATASET,
                "dataset_revision": DATASET_REVISION,
                "source_filter": SOURCE_FILTER,
                "turn_selection": "any_answered_user_turn",
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "template": "FastChat vicuna_v1.1",
                "hidden_size": hidden_size,
                "conversations": conversations,
                "rows": dict(counts),
                "inputs_sha256": file_sha256(inputs),
            },
        )
        staging.rename(output)


def jobs(prepared):
    with (prepared / "inputs.jsonl").open() as stream:
        yield from map(json.loads, stream)


def feature_values(prefix, names):
    for name in names:
        if name == "last_token":
            yield name, prefix[-1]
        elif name in POOL_WINDOWS:
            window = POOL_WINDOWS[name]
            values = prefix[-window:] if window is not None else prefix
            yield name, values.mean(axis=0, dtype=np.float32).astype(np.float16)
        else:
            tail = prefix[-64:]
            padded = np.zeros((64, prefix.shape[1]), dtype=np.float16)
            padded[-len(tail) :] = tail
            yield name, padded


def initialize(prepared, staging, manifest):
    with ExitStack() as stack:
        writers = {
            split: csv.DictWriter(
                stack.enter_context((staging / info["labels"]).open("w", newline="")), LABELS
            )
            for split, info in manifest["splits"].items()
        }
        for writer in writers.values():
            writer.writeheader()
        for job in jobs(prepared):
            for row in job["rows"]:
                if row["split"] in writers:
                    writers[row["split"]].writerow(row)
    for info in manifest["splits"].values():
        for name, filename in info["features"].items():
            matrix = np.lib.format.open_memmap(
                staging / filename,
                mode="w+",
                dtype=manifest["dtype"],
                shape=(info["rows"], *manifest["feature_shapes"][name]),
            )
            matrix.flush()
    write_json(staging / "manifest.json", manifest)
    write_json(
        staging / "progress.json",
        {"conversations": 0, "rows": dict.fromkeys(manifest["splits"], 0)},
    )


def layer_convention(layer):
    if layer is None:
        return FINAL_CONVENTION
    return f"Residual stream after decoder block {layer} within the prompt, without normalization"


def extract(
    prepared,
    output,
    batch_size,
    runtime,
    encode,
    features=DEFAULT_FEATURES,
    layer=None,
    splits=None,
):
    source = json.loads((prepared / "manifest.json").read_text())
    if source.get("schema") != PREPARED_SCHEMA:
        raise ValueError("Run prepare to create a single inputs.jsonl for extraction")
    if file_sha256(prepared / "inputs.jsonl") != source["inputs_sha256"]:
        raise ValueError("Prepared inputs changed")
    if not features or set(features) - FEATURE_AXES.keys():
        raise ValueError("Select at least one supported feature")
    shapes = {
        name: [*axes, source["hidden_size"]]
        for name, axes in FEATURE_AXES.items()
        if name in features
    }
    if splits is not None and (not splits or set(splits) - source["rows"].keys()):
        raise ValueError(f"Choose splits from {sorted(source['rows'])}")
    counts = {
        split: count for split, count in source["rows"].items() if splits is None or split in splits
    }
    manifest = {
        **source,
        "schema": FEATURE_SCHEMA,
        "feature_shapes": shapes,
        "dtype": "<f2",
        "feature_convention": layer_convention(layer),
        "label": "Recorded reply retokenized without added BOS or EOS",
        "key_columns": ["conversation_id", "message_index"],
        "splits": {
            split: {
                "rows": count,
                "features": {name: f"{split}_{name}.npy" for name in shapes},
                "labels": f"{split}_labels.csv",
            }
            for split, count in counts.items()
        },
        "batch_size": batch_size,
        "runtime": runtime,
    }
    if layer is not None:
        # Omitted for final-layer exports so existing manifests still resume and match.
        manifest["hidden_layer"] = layer
    if splits is not None:
        manifest["extracted_splits"] = sorted(counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            if json.loads((output / "manifest.json").read_text()) != manifest:
                raise ValueError("Output exists with a different extraction manifest")
            return
        staging = output.with_name(output.name + ".partial")
        if not staging.exists():
            bytes_per_row = sum(int(np.prod(shape)) for shape in shapes.values()) * 2
            required = sum(counts.values()) * bytes_per_row
            if shutil.disk_usage(output.parent).free < required:
                raise OSError(
                    f"Selected feature arrays require {required / 2**30:.1f} GiB of disk space"
                )
            with TemporaryDirectory(dir=output.parent) as temporary:
                initialize(prepared, Path(temporary), manifest)
                Path(temporary).rename(staging)
        if json.loads((staging / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume requires the same inputs, features, batch size, and runtime")
        arrays = {
            (split, name): np.load(staging / filename, mmap_mode="r+", allow_pickle=False)
            for split, info in manifest["splits"].items()
            for name, filename in info["features"].items()
        }
        progress = json.loads((staging / "progress.json").read_text())
        cursor = progress["conversations"]
        positions = progress["rows"]
        pending = islice(jobs(prepared), cursor, None)

        def commit():
            for array in arrays.values():
                array.flush()
            write_json(staging / "progress.json", {"conversations": cursor, "rows": positions})
            print(
                f"Committed {cursor:,} conversations, {sum(positions.values()):,} rows", flush=True
            )

        batches = 0
        while True:
            # Conversations without a selected split are skipped without a forward pass.
            batch, consumed = [], 0
            for job in pending:
                consumed += 1
                if any(row["split"] in counts for row in job["rows"]):
                    batch.append(job)
                    if len(batch) == batch_size:
                        break
            if not consumed:
                break
            activations = encode(batch) if batch else ()
            for job, states in zip(batch, activations, strict=True):
                if (
                    states.shape != (len(job["input_ids"]), source["hidden_size"])
                    or states.dtype != np.float16
                ):
                    raise ValueError("Expected native FP16 token states with the prepared shape")
                for row in job["rows"]:
                    if row["split"] not in counts:
                        continue
                    boundary = row["prompt_token_count"]
                    if not 0 < boundary <= len(states):
                        raise ValueError("Invalid prompt boundary")
                    split = row["split"]
                    for name, value in feature_values(states[:boundary], shapes):
                        if not np.isfinite(value).all():
                            raise ValueError(f"Nonfinite values for {name}")
                        arrays[split, name][positions[split]] = value
                    positions[split] += 1
            cursor += consumed
            batches += 1
            if batches % 8 == 0:
                commit()
        if positions != counts or cursor != source["conversations"]:
            raise ValueError("Extracted counts differ from prepared inputs")
        commit()
        files = sorted(
            path for path in staging.iterdir() if path.name not in {"progress.json", "SHA256SUMS"}
        )
        (staging / "SHA256SUMS").write_text(
            "".join(f"{file_sha256(path)}  {path.name}\n" for path in files)
        )
        staging.rename(output)


def vllm_encoder(batch_size):
    from vllm import LLM, PoolingParams
    from vllm.config import PoolerConfig

    if version("vllm").split("+")[0] != "0.20.2":
        raise RuntimeError("Use the pinned vLLM extraction environment")
    llm = LLM(
        model=MODEL,
        revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION,
        tokenizer_mode="slow",
        dtype="float16",
        quantization=None,
        tensor_parallel_size=1,
        runner="pooling",
        convert="embed",
        hf_overrides={"is_causal": True},
        max_model_len=CONTEXT,
        max_num_seqs=batch_size,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85,
        attention_backend="TRITON_ATTN",
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        seed=0,
        pooler_config=PoolerConfig(task="token_embed", pooling_type="ALL", use_activation=False),
    )

    def encode(inputs):
        results = llm.encode(
            [{"prompt_token_ids": job["input_ids"]} for job in inputs],
            pooling_params=PoolingParams(use_activation=False),
            pooling_task="token_embed",
            use_tqdm=False,
        )
        for job, result in zip(inputs, results, strict=True):
            if result.prompt_token_ids != job["input_ids"]:
                raise ValueError("Prompt/output alignment mismatch")
            yield result.outputs.data.detach().cpu().numpy()

    # A future suffix must leave every state in the original prefix unchanged.
    prefix = [1, 16644, 29901, 306, 2444]
    isolated, packed = list(encode([{"input_ids": prefix}, {"input_ids": prefix + [42, 43, 44]}]))
    relative_error = np.linalg.norm(
        isolated.astype(np.float32) - packed[: len(prefix)]
    ) / np.linalg.norm(isolated.astype(np.float32))
    norm = np.linalg.norm(isolated[-1].astype(np.float32))
    if not np.isfinite(relative_error) or relative_error > 0.01 or np.isclose(norm, 1, atol=0.01):
        raise ValueError("Causal or unnormalized hidden-state check failed")
    return encode


def block_state_encoder(model, device, pad_token_id=0):
    """Return unnormalized residual states from a model truncated after the chosen block."""

    import torch

    model = model.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(inputs):
        longest = max(len(job["input_ids"]) for job in inputs)
        ids = torch.full((len(inputs), longest), pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        for row, job in enumerate(inputs):
            ids[row, : len(job["input_ids"])] = torch.tensor(job["input_ids"])
            attention[row, : len(job["input_ids"])] = 1
        states = model(
            input_ids=ids.to(device), attention_mask=attention.to(device), use_cache=False
        ).last_hidden_state
        # Right padding leaves every real token's causal context unchanged.
        for row, job in enumerate(inputs):
            yield states[row, : len(job["input_ids"])].to("cpu", torch.float16).numpy()

    return encode


def check_block_states(encode):
    prefix = [1, 16644, 29901, 306, 2444]
    isolated, packed = list(encode([{"input_ids": prefix}, {"input_ids": prefix + [42, 43, 44]}]))
    relative_error = np.linalg.norm(
        isolated.astype(np.float32) - packed[: len(prefix)].astype(np.float32)
    ) / np.linalg.norm(isolated.astype(np.float32))
    if not np.isfinite(relative_error) or relative_error > 0.01:
        raise ValueError(f"Causal hidden-state check failed: {relative_error}")


def transformers_encoder(layer):
    """Load only the first `layer` Vicuna blocks; later weights are never materialized."""
    import torch
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION)
    if not 0 < layer <= config.num_hidden_layers:
        raise ValueError(f"--layer must be between 1 and {config.num_hidden_layers}")
    model = AutoModel.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        num_hidden_layers=layer,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda")
    if len(model.layers) != layer:
        raise ValueError("Model was not truncated to the requested block")
    model.norm = torch.nn.Identity()
    encode = block_state_encoder(model, "cuda", config.pad_token_id or 0)
    check_block_states(encode)
    return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("--output", type=Path, required=True)
    prepare_args.add_argument(
        "--limit", type=int, default=0, help="Train/validation conversations; zero scans all"
    )
    extract_args = commands.add_parser("extract")
    extract_args.add_argument("--input", type=Path, required=True)
    extract_args.add_argument("--output", type=Path, required=True)
    extract_args.add_argument("--batch-size", type=int, default=32)
    extract_args.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Save the raw residual stream after this decoder block with Transformers "
        "(default: final RMSNorm through vLLM)",
    )
    extract_args.add_argument(
        "--splits",
        choices=SPLITS,
        nargs="+",
        default=None,
        help="Extract only these splits; other conversations get no forward pass (default: all)",
    )
    extract_args.add_argument(
        "--features",
        choices=tuple(FEATURE_AXES),
        nargs="+",
        default=DEFAULT_FEATURES,
        help="Features to save (default: last_token)",
    )
    args = parser.parse_args()

    if args.stage == "prepare":
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        from fastchat.conversation import get_conv_template
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=MODEL_REVISION, use_fast=False, legacy=True
        )
        prepare(
            iter_source(),
            args.output,
            tokenizer,
            lambda: get_conv_template("vicuna_v1.1"),
            5120,
            args.limit,
        )
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose one CUDA GPU for extraction")
        backend = ("vllm",) if args.layer is None else ()
        runtime = {name: version(name) for name in (*backend, "torch", "transformers")} | {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "builder_sha256": file_sha256(Path(__file__)),
        }
        if args.layer is not None:
            runtime["backend"] = "transformers"
        encoder = None

        def encode(batch):
            nonlocal encoder
            if encoder is None:
                encoder = (
                    vllm_encoder(args.batch_size)
                    if args.layer is None
                    else transformers_encoder(args.layer)
                )
            return encoder(batch)

        extract(
            args.input,
            args.output,
            args.batch_size,
            runtime,
            encode,
            args.features,
            args.layer,
            args.splits,
        )


if __name__ == "__main__":
    main()
