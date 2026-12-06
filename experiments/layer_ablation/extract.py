"""Capture selected layers at existing prompt boundaries in one model pass."""

import argparse
import fcntl
import shutil
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .common import (
    DEFAULT_LAYERS,
    FEATURE_SCHEMA,
    file_sha256,
    read_jobs,
    read_json,
    read_rows,
    verify_prepared,
    write_json,
)


class BoundaryEncoder:
    """Keep selected vectors, never all-token activations from every layer."""

    def __init__(self, model, layers, device, pad_token_id=0, raw_final=False):
        self.model = model.eval().requires_grad_(False)
        self.raw_final = raw_final
        self.layers = tuple(layers)
        self.device = torch.device(device)
        self.pad_token_id = pad_token_id
        self.depth = model.config.num_hidden_layers
        if (
            len(set(layers)) != len(layers)
            or not layers
            or min(layers) < 0
            or max(layers) > self.depth
        ):
            raise ValueError(f"Choose distinct layer indices between 0 and {self.depth}")

    @torch.inference_mode()
    def __call__(self, jobs):
        boundaries = [
            (i, row["prompt_token_count"] - 1) for i, job in enumerate(jobs) for row in job["rows"]
        ]
        batch_indices = torch.tensor([i for i, _ in boundaries], device=self.device)
        positions = torch.tensor([position for _, position in boundaries], device=self.device)
        longest = max(len(job["input_ids"]) for job in jobs)
        ids = torch.full(
            (len(jobs), longest), self.pad_token_id, dtype=torch.long, device=self.device
        )
        attention = torch.zeros_like(ids)
        for i, job in enumerate(jobs):
            length = len(job["input_ids"])
            if any(not 0 < row["prompt_token_count"] <= length for row in job["rows"]):
                raise ValueError("Prompt boundary lies outside the prepared input")
            ids[i, :length] = torch.tensor(job["input_ids"], device=self.device)
            attention[i, :length] = 1
        snapshots, handles = {}, []

        def hook_for(layer):
            def capture(module, inputs, output):
                states = output[0] if isinstance(output, tuple) else output
                snapshots[layer] = (
                    states[batch_indices, positions]
                    .to(device="cpu", dtype=torch.float16)
                    .numpy()
                    .copy()
                )

            return capture

        try:
            for layer in self.layers:
                module = (
                    self.model.embed_tokens
                    if layer == 0
                    else self.model.norm
                    if layer == self.depth and not self.raw_final
                    else self.model.layers[layer - 1]
                )
                handles.append(module.register_forward_hook(hook_for(layer)))
            self.model(
                input_ids=ids,
                attention_mask=attention,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            for handle in handles:
                handle.remove()
        if set(snapshots) != set(self.layers):
            raise ValueError("A requested layer was not captured")
        return snapshots

    def check_causality(self):
        """Packed future turns must not change a preceding prompt's features."""
        prefix = [1, 7, 8, 9]
        jobs = [
            {"input_ids": ids, "rows": [{"prompt_token_count": len(prefix)}]}
            for ids in (prefix, prefix + [10, 11])
        ]
        isolated = self([jobs[0]])
        packed = self([jobs[1]])
        for layer in self.layers:
            left, right = isolated[layer].astype(np.float32), packed[layer].astype(np.float32)
            relative = np.linalg.norm(left - right) / max(float(np.linalg.norm(left)), 1e-6)
            if not np.isfinite(relative) or relative > 0.01:
                raise ValueError(f"Causal-prefix check failed at layer {layer}: {relative}")


def extract_features(
    prepared, output, layers, batch_size, encode, runtime, depth=40, raw_final=False
):
    source = verify_prepared(prepared)
    layers = tuple(sorted(layers))
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) > depth:
        raise ValueError(f"Choose distinct layers between 0 and {depth}")
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    rows = read_rows(prepared)
    count, width = len(rows), source["hidden_size"]
    contract = {
        "schema": FEATURE_SCHEMA,
        "source_manifest_sha256": file_sha256(prepared / "manifest.json"),
        "model": source["model"],
        "model_revision": source["model_revision"],
        "hidden_size": width,
        "num_hidden_layers": depth,
        "rows": count,
        "rows_sha256": file_sha256(prepared / "rows.csv"),
        "dtype": "float16",
        "batch_size": batch_size,
        "runtime": runtime,
        "layers": {
            str(layer): {
                "file": f"layer_{layer:02d}.npy",
                "convention": "token_embedding"
                if layer == 0
                else "final_rmsnorm"
                if layer == depth and not raw_final
                else "post_block_residual",
            }
            for layer in layers
        },
        "position": "prompt_token_count - 1; all eligible turns in each prepared conversation",
        "label": source["label"],
    }
    if raw_final:
        # Only recorded when set, so existing final-RMSNorm contracts still resume and match.
        contract["raw_final"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            if read_json(output / "contract.json") != contract:
                raise ValueError("Output already exists with a different extraction contract")
            if not (output / "complete.json").exists():
                raise ValueError("Output is incomplete")
            print(f"Features already complete: {output}")
            return
        partial = output.with_name(output.name + ".partial")
        if not partial.exists():
            required = count * width * 2 * len(layers)
            if shutil.disk_usage(output.parent).free < required:
                raise OSError(f"Need at least {required / 2**20:.1f} MiB for feature arrays")
            print(f"Feature arrays: {required / 2**20:.1f} MiB; {count} turns", flush=True)
            with TemporaryDirectory(dir=output.parent) as directory:
                staging = Path(directory)
                shutil.copyfile(prepared / "rows.csv", staging / "rows.csv")
                for info in contract["layers"].values():
                    array = np.lib.format.open_memmap(
                        staging / info["file"], mode="w+", dtype=np.float16, shape=(count, width)
                    )
                    array.flush()
                write_json(staging / "contract.json", contract)
                write_json(staging / "progress.json", {"conversations": 0, "rows": 0})
                staging.rename(partial)
        if read_json(partial / "contract.json") != contract:
            raise ValueError("Resume requires identical inputs, layers, batch size, and runtime")
        arrays = {
            layer: np.load(
                partial / contract["layers"][str(layer)]["file"], mmap_mode="r+", allow_pickle=False
            )
            for layer in layers
        }
        progress = read_json(partial / "progress.json")
        cursor, row_cursor = progress["conversations"], progress["rows"]
        skipped_conversations, skipped_rows = 0, 0
        for job in islice(read_jobs(prepared), cursor):
            skipped_conversations += 1
            skipped_rows += len(job["rows"])
        if skipped_conversations != cursor or skipped_rows != row_cursor:
            raise ValueError("Corrupt extraction progress")
        pending = islice(read_jobs(prepared), cursor, None)
        while batch := list(islice(pending, batch_size)):
            values = encode(batch)
            size = sum(len(job["rows"]) for job in batch)
            if set(values) != set(layers):
                raise ValueError("Encoder returned unexpected layers")
            for layer in layers:
                matrix = values[layer]
                if (
                    matrix.shape != (size, width)
                    or matrix.dtype != np.float16
                    or not np.isfinite(matrix).all()
                ):
                    raise ValueError(f"Invalid selected-token features at layer {layer}")
                arrays[layer][row_cursor : row_cursor + size] = matrix
                arrays[layer].flush()
            cursor += len(batch)
            row_cursor += size
            write_json(partial / "progress.json", {"conversations": cursor, "rows": row_cursor})
            print(f"Captured {cursor} conversations, {row_cursor} turns", flush=True)
        if row_cursor != count or cursor != sum(source["conversations"].values()):
            raise ValueError("Extraction row/conversation counts differ from preparation")
        manifest = {
            **contract,
            "layers": {
                key: {**info, "sha256": file_sha256(partial / info["file"])}
                for key, info in contract["layers"].items()
            },
        }
        write_json(partial / "manifest.json", manifest)
        write_json(partial / "complete.json", {"rows": count, "conversations": cursor})
        del arrays
        partial.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=Path("experiments/layer_ablation/artifacts/prepared")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/layer_ablation/artifacts/features")
    )
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--raw-final",
        action="store_true",
        help="Capture the last layer as the raw block output instead of after the final RMSNorm",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; activate your GPU environment")
    from transformers import AutoConfig, AutoModel

    source = verify_prepared(args.prepared)
    config = AutoConfig.from_pretrained(source["model"], revision=source["model_revision"])
    if config.model_type != "llama" or config.hidden_size != source["hidden_size"]:
        parser.error("Prepared inputs and model architecture differ")
    runtime = {name: version(name) for name in ("torch", "transformers", "numpy")} | {
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "extractor_sha256": file_sha256(Path(__file__)),
    }
    encoder = None

    def encode(batch):
        nonlocal encoder
        if encoder is None:
            model = AutoModel.from_pretrained(
                source["model"],
                revision=source["model_revision"],
                torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
                attn_implementation="sdpa",
            ).to(args.device)
            encoder = BoundaryEncoder(
                model, args.layers, args.device, config.eos_token_id or 0, args.raw_final
            )
            encoder.check_causality()
        return encoder(batch)

    extract_features(
        args.prepared,
        args.output,
        args.layers,
        args.batch_size,
        encode,
        runtime,
        config.num_hidden_layers,
        args.raw_final,
    )


if __name__ == "__main__":
    main()
