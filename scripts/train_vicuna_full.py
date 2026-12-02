"""Fit the raw-length Ridge and width-128 MLP on the last-token dataset."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from .export_vicuna_lmsys import file_sha256, write_json

SEED = 42
WIDTH = 128
DROPOUT = 0.25
RIDGE_PENALTY = 0.01
BLOCK_ROWS = 8192
BATCH_ROWS = 2048
MAX_EPOCHS = 12
PATIENCE = 3


def load_split(directory, manifest, split):
    info = manifest["splits"][split]
    files = info["features"]
    last_token = files if isinstance(files, str) else files.get("last_token")
    if last_token is None:
        raise ValueError("Training requires the last_token feature")
    features = np.load(directory / last_token, mmap_mode="r", allow_pickle=False)
    with (directory / info["labels"]).open(newline="") as stream:
        lengths = np.fromiter(
            (int(row["response_token_count"]) for row in csv.DictReader(stream)), np.float32
        )
    if (
        features.shape != (info["rows"], manifest["hidden_size"])
        or features.dtype != np.float16
        or len(lengths) != len(features)
        or not len(lengths)
    ):
        raise ValueError(f"Invalid or empty {split} split")
    return features, lengths


def blocks(count, size):
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


def fit_ridge(features, lengths, device):
    """Solve standardized Ridge from streamed training moments."""
    width = features.shape[1]
    count = len(lengths)
    moment = np.zeros((width + 2, width + 2), np.float64)
    for rows in blocks(count, BLOCK_ROWS):
        block = np.empty((len(lengths[rows]), width + 2), np.float32)
        block[:, :width], block[:, width], block[:, width + 1] = features[rows], lengths[rows], 1
        values = torch.from_numpy(block).to(device)
        moment += (values.T @ values).cpu().numpy()
    mean = moment[:width, -1] / count
    scale = np.sqrt(np.maximum(moment.diagonal()[:width] / count - mean**2, 1e-12))
    target_mean = float(lengths.mean(dtype=np.float64))
    gram = moment[:width, :width] - count * np.outer(mean, mean)
    gram /= scale[:, None]
    gram /= scale
    gram.flat[:: width + 1] += RIDGE_PENALTY * count
    cross = (moment[:width, -2] - count * mean * target_mean) / scale
    weight = np.linalg.solve(gram, cross) / scale
    bias = target_mean - mean @ weight
    return weight, bias, mean, scale


def metrics(actual, estimate):
    actual = actual.astype(np.float64)
    error = np.maximum(0, estimate.astype(np.float64)) - actual
    mse = float(np.mean(error**2))
    variance = float(np.var(actual))
    return {
        "mse": mse,
        "r2": 1 - mse / variance if variance else None,
        "mae": float(np.abs(error).mean()),
    }


@torch.inference_mode()
def predict(features, device, head):
    outputs = []
    for rows in blocks(len(features), BATCH_ROWS):
        values = torch.from_numpy(features[rows].copy()).to(device).float()
        outputs.append(head(values).flatten().cpu().numpy())
    return np.concatenate(outputs)


def fit_mlp(
    train, validation, mean, scale, device, width=WIDTH, epochs=MAX_EPOCHS, patience=PATIENCE
):
    features, lengths = train
    val_features, val_lengths = validation
    target_mean, target_scale = float(lengths.mean()), max(float(lengths.std()), 1e-6)
    target = (lengths - target_mean) / target_scale
    mean = torch.tensor(mean, dtype=torch.float32, device=device)
    scale = torch.tensor(scale, dtype=torch.float32, device=device)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    head = nn.Sequential(
        nn.Linear(features.shape[1], width), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(width, 1)
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    training_blocks = list(blocks(len(features), BLOCK_ROWS))
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        head.train()
        for index in rng.permutation(len(training_blocks)):
            rows = training_blocks[index]
            values = torch.from_numpy(features[rows].copy()).to(device).float()
            order = rng.permutation(len(target[rows]))
            positions = torch.from_numpy(order).to(device)
            targets = torch.from_numpy(target[rows][order]).to(device)
            for batch in blocks(len(order), BATCH_ROWS):
                x = values.index_select(0, positions[batch])
                optimizer.zero_grad()
                loss = (head((x - mean) / scale).flatten() - targets[batch]).square().mean()
                loss.backward()
                optimizer.step()
        head.eval()
        estimate = predict(val_features, device, lambda x: head((x - mean) / scale))
        result = metrics(val_lengths, estimate * target_scale + target_mean)
        history.append({"epoch": epoch, **result})
        print(json.dumps(history[-1]), flush=True)
        if result["mse"] < best:
            best, best_epoch = result["mse"], epoch
            first = head[0].weight.detach().cpu() / scale.cpu()
            weights = (
                first,
                head[0].bias.detach().cpu() - first @ mean.cpu(),
                head[3].weight.detach().cpu() * target_scale,
                head[3].bias.detach().cpu() * target_scale + target_mean,
            )
        elif epoch - best_epoch >= patience:
            break
    return weights, best_epoch, history


def save_head(path, tensors, train, validation, device, layer=None):
    first_weight, first_bias, final_weight, final_bias = tensors
    width, hidden_size = first_weight.shape
    metadata = {
        "contract_version": "1",
        "hidden_size": str(hidden_size),
        "mlp_hidden_size": str(width),
        "dropout": str(DROPOUT),
    }
    if layer is not None:
        # Serving accepts only contract 1, which means final RMSNorm input. An intermediate-layer
        # head must be rejected there until the scheduler can supply that block's states.
        metadata |= {"contract_version": "2", "hidden_layer": str(layer)}
    save_file(
        dict(
            zip(
                ("layers.0.weight", "layers.0.bias", "layers.3.weight", "layers.3.bias"),
                tensors,
                strict=True,
            )
        ),
        path,
        metadata=metadata,
    )
    first_weight, first_bias, final_weight, final_bias = (tensor.to(device) for tensor in tensors)

    def head(x):
        return nn.functional.linear(
            nn.functional.linear(x, first_weight, first_bias).relu(), final_weight, final_bias
        )

    return {
        split: metrics(lengths, predict(features, device, head))
        for split, (features, lengths) in (("train", train), ("validation", validation))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument("--width", type=int, default=WIDTH, help="MLP hidden width")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="Maximum MLP epochs")
    parser.add_argument(
        "--patience", type=int, default=PATIENCE, help="Stop after this many epochs without gain"
    )
    args = parser.parse_args()
    if min(args.width, args.epochs, args.patience) < 1:
        parser.error("--width, --epochs, and --patience must be positive")
    default_device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    device = torch.device(args.device or default_device)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] not in {
        "predbatch.vicuna.last-token.v1",
        "predbatch.vicuna.hidden-states.v1",
    }:
        raise ValueError("Use a Vicuna NumPy export containing last_token")
    train = load_split(args.data, manifest, "train")
    validation = load_split(args.data, manifest, "validation")
    layer = manifest.get("hidden_layer")
    args.output.mkdir(parents=True)

    weight, bias, mean, scale = fit_ridge(*train, device)
    weight, bias = (
        torch.tensor(weight, dtype=torch.float32),
        torch.tensor(bias, dtype=torch.float32),
    )
    # ReLU(z) - ReLU(-z) preserves the affine Ridge model in the vLLM checkpoint format.
    ridge = (
        torch.stack((weight, -weight)),
        torch.stack((bias, -bias)),
        torch.tensor([[1.0, -1.0]]),
        torch.zeros(1),
    )
    results = {
        "data_manifest_sha256": file_sha256(manifest_path),
        "model_revision": manifest["model_revision"],
        "training_script_sha256": file_sha256(Path(__file__)),
        "seed": SEED,
        "mlp_settings": {"width": args.width, "max_epochs": args.epochs, "patience": args.patience},
        "device": str(device),
        "hidden_layer": layer,
        "feature_convention": manifest.get("feature_convention"),
        "train_rows": len(train[1]),
        "validation_rows": len(validation[1]),
        "versions": {name: version(name) for name in ("numpy", "torch", "safetensors")},
        "ridge": save_head(
            args.output / "ridge.safetensors", ridge, train, validation, device, layer
        ),
    }
    write_json(args.output / "summary.json", results)
    weights, epoch, history = fit_mlp(
        train, validation, mean, scale, device, args.width, args.epochs, args.patience
    )
    results["mlp"] = {
        "best_epoch": epoch,
        "history": history,
        **save_head(args.output / "mlp.safetensors", weights, train, validation, device, layer),
    }
    write_json(args.output / "summary.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
