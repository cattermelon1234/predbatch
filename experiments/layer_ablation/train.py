"""Fit matched Ridge, MLP-128, MLP-256, and prompt-length baselines."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .common import (
    DEFAULT_LAYERS,
    feature_matrix,
    file_sha256,
    load_features,
    metrics,
    write_json,
    write_table,
)

CHECKPOINT_CONTRACT = "predbatch.layer-ablation.head.v1"


def ridge_coefficients(x, y, penalty=0.01, tolerance=1e-7, max_iterations=2000):
    """Solve standardized Ridge by matrix-free conjugate gradients, without a D² Gram matrix."""
    if penalty <= 0:
        raise ValueError("Ridge penalty must be positive")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    alpha = penalty * len(y)

    def product(vector):
        return x.T @ (x @ vector) + alpha * vector

    rhs = x.T @ y
    result = np.zeros(x.shape[1], dtype=np.float64)
    residual = rhs.copy()
    direction = residual.copy()
    squared = float(residual @ residual)
    threshold = max(squared * tolerance**2, 1e-24)
    for _ in range(max_iterations):
        if squared <= threshold:
            return result
        value = product(direction)
        step = squared / float(direction @ value)
        result += step * direction
        residual -= step * value
        updated = float(residual @ residual)
        direction = residual + (updated / squared) * direction
        squared = updated
    raise ValueError("Ridge solver did not converge; increase --ridge-iterations")


def make_mlp(dimension, width, dropout=0.25):
    return nn.Sequential(
        nn.Linear(dimension, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 1)
    )


def fold_mlp(head, mean, scale, target_mean, target_scale):
    """Fold train-only feature and target normalization into inference weights."""
    first = head[0].weight.detach().cpu().clone() / torch.as_tensor(scale, dtype=torch.float32)
    return {
        "layers.0.weight": first.contiguous(),
        "layers.0.bias": (
            head[0].bias.detach().cpu().clone() - first @ torch.as_tensor(mean, dtype=torch.float32)
        ).contiguous(),
        "layers.3.weight": (head[3].weight.detach().cpu().clone() * target_scale).contiguous(),
        "layers.3.bias": (
            head[3].bias.detach().cpu().clone() * target_scale + target_mean
        ).contiguous(),
    }


def fit_mlp(
    train_x,
    train_y,
    val_x,
    val_y,
    mean,
    scale,
    width,
    seed,
    device,
    epochs=100,
    patience=10,
    batch_size=128,
    dropout=0.25,
):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = make_mlp(train_x.shape[1], width, dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    target_mean = float(np.mean(train_y, dtype=np.float64))
    target_scale = max(float(np.std(train_y, dtype=np.float64)), 1e-6)
    x = torch.tensor((train_x - mean) / scale, dtype=torch.float32, device=device)
    y = torch.tensor((train_y - target_mean) / target_scale, dtype=torch.float32, device=device)
    validation = torch.tensor((val_x - mean) / scale, dtype=torch.float32, device=device)
    best, best_epoch, state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(y), generator=generator).to(device)
        for indices in order.split(batch_size):
            optimizer.zero_grad()
            loss = (head(x[indices]).squeeze(-1) - y[indices]).square().mean()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            prediction = torch.cat(
                [head(batch).squeeze(-1) for batch in validation.split(batch_size)]
            )
            prediction = prediction.cpu().numpy().astype(np.float64) * target_scale + target_mean
        score = metrics(val_y, prediction)
        history.append({"epoch": epoch, **score})
        if score["mse"] < best:
            best, best_epoch = score["mse"], epoch
            state = fold_mlp(head, mean, scale, target_mean, target_scale)
        elif epoch - best_epoch >= patience:
            break
    if state is None:
        raise ValueError("MLP produced no finite validation checkpoint")
    return state, best_epoch, history


def save_checkpoint(path, weights, record, feature_manifest_sha256):
    metadata = {
        "contract_version": CHECKPOINT_CONTRACT,
        "feature_manifest_sha256": feature_manifest_sha256,
        "configuration": json.dumps(record, sort_keys=True),
        "normalization": "folded into weights; raw feature input",
    }
    save_file(
        {key: value.detach().cpu().float().contiguous() for key, value in weights.items()},
        str(path),
        metadata=metadata,
    )


@torch.inference_mode()
def predict_checkpoint(path, inputs, device="cpu", batch_size=2048):
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
    if metadata.get("contract_version") != CHECKPOINT_CONTRACT:
        raise ValueError("Not a layer-ablation checkpoint")
    configuration = json.loads(metadata["configuration"])
    weights = load_file(str(path))
    if configuration["model"].startswith("mlp"):
        head = make_mlp(inputs.shape[1], configuration["width"], configuration["dropout"])
        head.load_state_dict(
            {key.removeprefix("layers."): value for key, value in weights.items()}, strict=True
        )
        head = head.to(device).eval()
    else:
        head = nn.Linear(inputs.shape[1], 1)
        head.load_state_dict(weights, strict=True)
        head = head.to(device).eval()
    chunks = []
    for start in range(0, len(inputs), batch_size):
        batch = torch.tensor(
            np.asarray(inputs[start : start + batch_size]), dtype=torch.float32, device=device
        )
        chunks.append(head(batch).squeeze(-1).cpu().numpy())
    return np.maximum(np.concatenate(chunks).astype(np.float64), 0)


def aggregate(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["model"], row["layer"]].append(row)
    results = []
    for (model, layer), group in groups.items():
        result = {
            "model": model,
            "layer": layer,
            "runs": len(group),
            "parameters": group[0]["parameters"],
        }
        for metric in ("mae", "mse", "rmse", "r2", "pearson", "spearman"):
            values = [row[metric] for row in group if row[metric] is not None]
            result[metric] = float(np.mean(values)) if values else None
            result[metric + "_std"] = float(np.std(values)) if values else None
        results.append(result)
    return sorted(results, key=lambda row: row["mse"])


def train_grid(
    data,
    output,
    layers=DEFAULT_LAYERS,
    widths=(128, 256),
    seeds=(42, 43, 44),
    device="cpu",
    epochs=100,
    patience=10,
    batch_size=128,
    dropout=0.25,
    ridge_penalty=0.01,
    ridge_iterations=2000,
):
    manifest, rows = load_features(data)
    if not seeds or len(set(seeds)) != len(seeds) or not widths or len(set(widths)) != len(widths):
        raise ValueError("Specify distinct seeds and widths")
    if min(widths) < 1 or min(epochs, patience, batch_size) < 1 or not 0 <= dropout < 1:
        raise ValueError("Invalid MLP training settings")
    if (
        len(set(layers)) != len(layers)
        or not layers
        or any(str(layer) not in manifest["layers"] for layer in layers)
    ):
        raise ValueError("Requested layer was not extracted")
    masks = {
        split: np.array([row["split"] == split for row in rows])
        for split in ("train", "validation", "test")
    }
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("Need nonempty train, validation, and test conversation groups")
    target = np.array([row["response_token_count"] for row in rows], dtype=np.float64)
    if not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("Invalid response lengths")
    if output.exists():
        raise FileExistsError("Choose a new training output directory")
    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    digest = file_sha256(data / "manifest.json")
    records, artifacts, feature_stats = [], [], {}
    settings = {
        "layers": list(layers),
        "widths": list(widths),
        "seeds": list(seeds),
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "dropout": dropout,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "ridge_penalty_per_example": ridge_penalty,
        "device": str(device),
        "selection": "lowest mean validation token MSE across seeds",
        "feature_manifest_sha256": digest,
        "training_code_sha256": file_sha256(Path(__file__)),
    }
    write_json(output / "settings.json", settings)

    def record(name, model, layer, weights, val_x, seconds, seed=None, width=None, **extra):
        info = {
            "id": name,
            "model": model,
            "layer": layer,
            "seed": seed,
            "width": width,
            "dropout": dropout,
            "parameters": sum(tensor.numel() for tensor in weights.values()),
            **extra,
        }
        path = output / "checkpoints" / f"{name}.safetensors"
        save_checkpoint(path, weights, info, digest)
        prediction = predict_checkpoint(path, val_x, device)
        row = {**info, "seconds": seconds, **metrics(target[masks["validation"]], prediction)}
        records.append(row)
        artifacts.append(
            {**info, "checkpoint": str(path.relative_to(output)), "sha256": file_sha256(path)}
        )
        write_table(output / "validation_runs.csv", records)
        write_json(output / "progress.json", artifacts)
        print(json.dumps(row), flush=True)

    prompt = np.array([row["prompt_token_count"] for row in rows], dtype=np.float64)[:, None]
    started = time.perf_counter()
    design = np.column_stack((prompt[masks["train"]], np.ones(masks["train"].sum())))
    coefficients = np.linalg.lstsq(design, target[masks["train"]], rcond=None)[0]
    record(
        "prompt_length",
        "prompt_length",
        None,
        {
            "weight": torch.tensor(coefficients[:1].reshape(1, 1)),
            "bias": torch.tensor(coefficients[1:]),
        },
        prompt[masks["validation"]],
        time.perf_counter() - started,
    )

    for layer in layers:
        matrix = feature_matrix(data, manifest, layer)
        train_x = np.asarray(matrix[masks["train"]], dtype=np.float32)
        val_x = np.asarray(matrix[masks["validation"]], dtype=np.float32)
        if not np.isfinite(train_x).all() or not np.isfinite(val_x).all():
            raise ValueError(f"Nonfinite features at layer {layer}")
        mean = np.mean(train_x, axis=0, dtype=np.float64)
        raw_scale = np.std(train_x, axis=0, dtype=np.float64)
        scale = np.maximum(raw_scale, 1e-6)
        feature_stats[str(layer)] = {
            "constant_feature_fraction": float(np.mean(raw_scale == 0)),
            "convention": manifest["layers"][str(layer)]["convention"],
        }
        started = time.perf_counter()
        train_y = target[masks["train"]]
        target_mean = float(train_y.mean())
        standardized = ridge_coefficients(
            (train_x - mean) / scale,
            train_y - target_mean,
            ridge_penalty,
            max_iterations=ridge_iterations,
        )
        weight = standardized / scale
        bias = target_mean - mean @ weight
        record(
            f"ridge_l{layer:02d}",
            "ridge",
            layer,
            {"weight": torch.tensor(weight[None]), "bias": torch.tensor([bias])},
            val_x,
            time.perf_counter() - started,
        )
        for width in widths:
            for seed in seeds:
                started = time.perf_counter()
                weights, best_epoch, history = fit_mlp(
                    train_x,
                    train_y,
                    val_x,
                    target[masks["validation"]],
                    mean,
                    scale,
                    width,
                    seed,
                    device,
                    epochs,
                    patience,
                    batch_size,
                    dropout,
                )
                name = f"mlp{width}_l{layer:02d}_s{seed}"
                write_json(output / f"{name}_history.json", history)
                record(
                    name,
                    f"mlp{width}",
                    layer,
                    weights,
                    val_x,
                    time.perf_counter() - started,
                    seed,
                    width,
                    best_epoch=best_epoch,
                )
    summary = aggregate(records)
    write_table(output / "validation_summary.csv", summary)
    write_json(
        output / "manifest.json",
        {
            "schema": "predbatch.layer-ablation.training.v1",
            **settings,
            "artifacts": artifacts,
            "feature_diagnostics": feature_stats,
            "selected_configuration": summary[0],
            "rows": {key: int(value.sum()) for key, value in masks.items()},
        },
    )
    write_json(output / "complete.json", {"runs": len(records), "configurations": len(summary)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("experiments/layer_ablation/artifacts/features")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/layer_ablation/artifacts/models")
    )
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--widths", type=int, nargs="+", default=(128, 256))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--ridge-penalty", type=float, default=0.01)
    parser.add_argument("--ridge-iterations", type=int, default=2000)
    args = parser.parse_args()
    train_grid(
        args.data,
        args.output,
        args.layers,
        args.widths,
        args.seeds,
        args.device,
        args.epochs,
        args.patience,
        args.batch_size,
        args.dropout,
        args.ridge_penalty,
        args.ridge_iterations,
    )


if __name__ == "__main__":
    main()
