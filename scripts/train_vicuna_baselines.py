"""Train CPU length-prediction baselines on the completed pilot splits."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .export_vicuna_lmsys import file_sha256, write_json
from .vicuna_shards import FEATURES
from .vicuna_training_data import load_labels, load_pooled_vectors

SEED = 42
HIDDEN_SIZE = 128
EPOCHS = 12
BATCH_SIZE = 512
RIDGE_PENALTY = 0.01
LEARNING_RATE = 0.001
DROPOUT = 0.1


def standardize(matrix, train_mask):
    train = torch.from_numpy(matrix[train_mask])
    validation = torch.from_numpy(matrix[~train_mask])
    mean = train.mean(dim=0)
    scale = train.std(dim=0, correction=0).clamp_min_(1e-6)
    for values in (train, validation):
        values.sub_(mean).div_(scale)
    return train, validation, mean, scale


def predict(model, inputs):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch).squeeze(-1) for batch in inputs.split(BATCH_SIZE)]).numpy()


def fit_mlp(train_x, train_y, val_x, val_y, to_tokens, score):
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Linear(train_x.shape[1], HIDDEN_SIZE),
        nn.GELU(),
        nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN_SIZE, 1),
    )
    train = DataLoader(TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True,
                       generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    history = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train:
            optimizer.zero_grad()
            loss = (model(x).squeeze(-1) - y).square().mean()
            loss.backward()
            optimizer.step()
        prediction = to_tokens(predict(model, val_x))
        metrics = score(val_y, prediction)
        history.append({"epoch": epoch, **metrics})
        if best is None or metrics["mse"] < best[0]:
            best = (metrics["mse"], epoch, prediction, {
                key: value.detach().clone() for key, value in model.state_dict().items()
            })
    return best[1], best[2], best[3], history


def score(actual, prediction):
    return {
        "r2": float(r2_score(actual, prediction)),
        "mse": float(mean_squared_error(actual, prediction)),
        "mae": float(mean_absolute_error(actual, prediction)),
    }


def run(data, output):
    labels = load_labels(data)
    if set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Expected only pilot train and validation rows")
    if labels.groupby("conversation_id")["split"].nunique().max() != 1:
        raise ValueError("Conversation crosses train and validation")

    train_mask = labels["split"].eq("train").to_numpy()
    target = labels["response_token_count"].to_numpy(dtype=np.float32)
    train_raw, val_y = target[train_mask], target[~train_mask]
    target_mean, target_scale = float(train_raw.mean()), float(train_raw.std())
    train_y = torch.from_numpy((train_raw - target_mean) / target_scale)

    def to_tokens(values):
        return np.maximum(values.astype(np.float64) * target_scale + target_mean, 0)

    output.mkdir(parents=True)
    write_json(output / "manifest.json", {
        "seed": SEED, "target": "raw historical response tokens, standardized on train",
        "train_rows": len(train_y), "validation_rows": len(val_y),
        "data_manifest_sha256": file_sha256(data / "manifest.json"),
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in (
            "train_vicuna_baselines.py", "vicuna_training_data.py", "vicuna_shards.py"
        )},
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "torch")},
        "ridge_penalty_per_example": RIDGE_PENALTY,
        "mlp": {"hidden_size": HIDDEN_SIZE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                "weight_decay": 0.01, "dropout": DROPOUT, "device": "cpu",
                "early_selection": "lowest validation token MSE"},
    })

    results = []
    predictions = {}

    def record(name, prediction, seconds, **details):
        predictions[name] = prediction.astype(np.float32)
        result = {"model": name, **score(val_y, prediction), "seconds": seconds, **details}
        results.append(result)
        write_json(output / "metrics.json", sorted(results, key=lambda row: row["mse"]))
        print(json.dumps(result), flush=True)

    def compare(name, features, names):
        train_x, val_x, mean, scale = features
        stats = {"feature_mean": mean, "feature_scale": scale, "feature_names": names,
                 "target_mean": target_mean, "target_scale": target_scale}
        started = time.perf_counter()
        ridge = Ridge(alpha=RIDGE_PENALTY * len(train_y), solver="lsqr", tol=1e-5)
        ridge.fit(train_x.numpy(), train_y.numpy())
        ridge_prediction = to_tokens(ridge.predict(val_x.numpy()))
        np.savez(output / f"ridge_{name}.npz",
                 coefficients=ridge.coef_, intercept=ridge.intercept_,
                 **{key: value.numpy() if isinstance(value, torch.Tensor) else value
                    for key, value in stats.items()})
        record(f"ridge_{name}", ridge_prediction, time.perf_counter() - started)

        started = time.perf_counter()
        best_epoch, prediction, state, history = fit_mlp(train_x, train_y, val_x, val_y, to_tokens, score)
        torch.save({**stats, "state_dict": state, "hidden_size": HIDDEN_SIZE,
                    "dropout": DROPOUT}, output / f"mlp_{name}.pt")
        write_json(output / f"mlp_{name}_history.json", history)
        record(f"mlp_{name}", prediction, time.perf_counter() - started, best_epoch=best_epoch)

    record("train_mean", np.full(len(val_y), target_mean), 0)
    prompt = standardize(labels[["prompt_token_count"]].to_numpy(dtype=np.float32), train_mask)
    compare("prompt_only", prompt, ["prompt_token_count"])

    pooled = []
    for feature in FEATURES[:-1]:
        print(f"Loading {feature}", flush=True)
        vectors = standardize(load_pooled_vectors(data, labels, feature), train_mask)
        compare(feature, vectors, [feature])
        pooled.append(vectors)
    combined = tuple(torch.cat(items, dim=-1) for items in zip(*pooled, prompt))
    del pooled
    compare("all_pooled_and_prompt", combined, [*FEATURES[:-1], "prompt_token_count"])

    report = pd.DataFrame(results).sort_values("mse")
    report.to_csv(output / "metrics.csv", index=False)
    example_ids = labels.loc[~train_mask, "conversation_id"] + ":" + labels.loc[
        ~train_mask, "message_index"
    ].astype(str)
    np.savez(output / "validation_predictions.npz", actual_tokens=val_y,
             example_ids=example_ids.to_numpy(dtype=str), **predictions)
    print(report.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        run(args.data, args.output)


if __name__ == "__main__":
    main()
