"""Plot base residuals and test corrections trained on grouped out-of-fold errors."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .export_vicuna_lmsys import file_sha256, write_json
from .train_vicuna_baselines import (
    BATCH_SIZE,
    DROPOUT,
    HIDDEN_SIZE,
    LEARNING_RATE,
    RIDGE_PENALTY,
    SEED,
    fit_mlp,
    predict,
    score,
    standardize,
)
from .vicuna_training_data import load_labels, load_pooled_vectors


POOL_NAMES = ("last8_pool", "last32_pool", "mean_pool")
FOLDS = 5


def crossfit_base(vectors, target, groups, epochs):
    estimates = np.full(len(target), np.nan, dtype=np.float32)
    folds = GroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, held_out) in enumerate(folds.split(vectors, target, groups), 1):
        train_mask = np.zeros(len(target), dtype=bool)
        train_mask[train] = True
        train_x, holdout_x, _, _ = standardize(vectors, train_mask)
        y = target[train_mask]
        mean, scale = y.mean(), y.std()
        train_y = torch.from_numpy((y - mean) / scale)

        torch.manual_seed(SEED)
        head = nn.Sequential(nn.Linear(train_x.shape[1], HIDDEN_SIZE), nn.GELU(),
                             nn.Dropout(DROPOUT), nn.Linear(HIDDEN_SIZE, 1))
        optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        batches = DataLoader(TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED))
        for _ in range(epochs):
            head.train()
            for x, y in batches:
                optimizer.zero_grad()
                loss = (head(x).squeeze(-1) - y).square().mean()
                loss.backward()
                optimizer.step()
        estimates[~train_mask] = np.maximum(predict(head, holdout_x) * scale + mean, 0)
        print(f"Base fold {fold}/{FOLDS}: {len(held_out):,} held-out rows", flush=True)
    if not np.isfinite(estimates).all():
        raise ValueError("Missing out-of-fold prediction")
    return estimates


def plot_residuals(output, prediction, residual):
    fig, (scatter, histogram) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    density = scatter.hexbin(prediction, residual, gridsize=43, mincnt=1, bins="log", cmap="viridis")
    fig.colorbar(density, ax=scatter, label="Rows per hexagon")
    bins = pd.qcut(prediction, 12, duplicates="drop")
    trend = pd.DataFrame({"predicted": prediction, "residual": residual}).groupby(
        bins, observed=True
    ).median()
    scatter.plot(trend["predicted"], trend["residual"], color="#df681c", marker="o", ms=4,
                 label="Median by prediction bin")
    scatter.axhline(0, color="black", lw=1, linestyle=":")
    scatter.set(xlabel="Predicted response length (tokens)", ylabel="Actual − predicted (tokens)",
                title="Residuals by predicted length")
    scatter.legend(loc="upper left")
    histogram.hist(residual, bins=60, color="#2b7996")
    histogram.axvline(0, color="black", lw=1, linestyle=":")
    histogram.set(xlabel="Actual − predicted (tokens)", ylabel="Validation rows",
                  title=f"Residual distribution · {len(residual):,} rows")
    fig.savefig(output / "last-token-residuals.png", dpi=180)
    plt.close(fig)


def plot_corrections(output, results):
    rows = sorted((row for row in results if row["model"] != "uncorrected"),
                  key=lambda row: row["mse_reduction_percent"])
    labels = [row["model"].replace("_pool", "").replace("mean", "full mean") for row in rows]
    changes = [row["mse_reduction_percent"] for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5.7), layout="constrained")
    ax.barh(labels, changes, color=["#2b7996" if value >= 0 else "#c46b4d" for value in changes])
    ax.axvline(0, color="black", lw=1)
    ax.set(xlabel="Validation MSE reduction versus the uncorrected head (%)",
           title="Do pooled states improve residual correction?")
    fig.savefig(output / "residual-corrections.png", dpi=180)
    plt.close(fig)


def run(data, base, output, strong_ridge_from=None):
    labels = load_labels(data)
    if set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Expected pilot train and validation only")
    train_mask = labels["split"].eq("train").to_numpy()
    target = labels["response_token_count"].to_numpy(dtype=np.float32)
    base_manifest = json.loads((base / "manifest.json").read_text())
    if base_manifest["data_manifest_sha256"] != file_sha256(data / "manifest.json"):
        raise ValueError("Base run and selected dataset differ")
    baseline_predictions_hash = file_sha256(base / "validation_predictions.npz")
    base_result = next(row for row in json.loads((base / "metrics.json").read_text())
                       if row["model"] == "mlp_last_token")
    keys = labels["conversation_id"] + ":" + labels["message_index"].astype(str)
    with np.load(base / "validation_predictions.npz", allow_pickle=False) as saved:
        if (not np.array_equal(saved["example_ids"], keys[~train_mask].to_numpy())
                or not np.array_equal(saved["actual_tokens"], target[~train_mask])):
            raise ValueError("Base predictions do not align with validation labels")
        base_val = saved["mlp_last_token"]

    output.mkdir(parents=True)
    val_residual = target[~train_mask] - base_val
    plot_residuals(output, base_val, val_residual)
    baseline_mse = score(target[~train_mask], base_val)["mse"]

    if strong_ridge_from is None:
        last_token = load_pooled_vectors(data, labels[train_mask], "last_token")
        base_train = crossfit_base(last_token, target[train_mask],
                                   labels.loc[train_mask, "conversation_id"].to_numpy(), base_result["best_epoch"])
        del last_token
    else:
        previous = json.loads((strong_ridge_from / "summary.json").read_text())
        if (previous["baseline_predictions_sha256"] != baseline_predictions_hash
                or previous["baseline_manifest_sha256"] != file_sha256(base / "manifest.json")):
            raise ValueError("Saved cross-fit predictions belong to a different base run")
        with np.load(strong_ridge_from / "predictions.npz", allow_pickle=False) as prior:
            base_train = prior["training_oof_prediction"]
        if base_train.shape != (int(train_mask.sum()),) or not np.isfinite(base_train).all():
            raise ValueError("Saved cross-fit predictions do not match the training rows")
    train_residual = target[train_mask] - base_train
    mean, scale = train_residual.mean(), train_residual.std()
    train_y = torch.from_numpy((train_residual - mean) / scale)
    base_prediction = np.empty(len(labels), dtype=np.float32)
    base_prediction[train_mask], base_prediction[~train_mask] = base_train, base_val
    spline = SplineTransformer(n_knots=6, degree=2, knots="quantile", include_bias=False)
    spline.fit(base_train.reshape(-1, 1))
    calibration = spline.transform(base_prediction.reshape(-1, 1)).astype(np.float32)

    results, corrections = [], {}

    def record(name, correction, **details):
        corrections[name] = correction.astype(np.float32)
        residual = score(val_residual, correction)
        final = score(target[~train_mask], np.maximum(base_val + correction, 0))
        row = {"model": name, "residual_r2": residual["r2"], **final,
               "mse_reduction_percent": 100 * (1 - final["mse"] / baseline_mse), **details}
        results.append(row)
        write_json(output / "metrics.json", sorted(results, key=lambda item: item["mse"]))
        print(json.dumps(row), flush=True)

    def residual_units(values):
        return values.astype(np.float64) * scale + mean

    record("uncorrected", np.zeros_like(base_val))
    record("train residual bias", np.full_like(base_val, mean))
    pooled = {name: load_pooled_vectors(data, labels, name) for name in POOL_NAMES}

    def features(names):
        return standardize(np.concatenate([calibration, *(pooled[name] for name in names)], axis=1),
                           train_mask)[:2]

    def ridge(names):
        train_x, val_x = features(names)
        penalty = 1.0 if names and strong_ridge_from is not None else RIDGE_PENALTY
        model = Ridge(alpha=penalty * len(train_y), solver="lsqr", tol=1e-5)
        model.fit(train_x.numpy(), train_y.numpy())
        name = "ridge: " + " + ".join(names) if names else "calibration only"
        record(name, residual_units(model.predict(val_x.numpy())), ridge_penalty=penalty)
        return results[-1]["mse"]

    ridge(())
    combinations_scores = {}
    for size in (1, 2, 3):
        for names in combinations(POOL_NAMES, size):
            combinations_scores[names] = ridge(names)
    if strong_ridge_from is None:
        best_ridge = min(combinations_scores, key=combinations_scores.get)
        for names in dict.fromkeys((best_ridge, POOL_NAMES)):
            train_x, val_x = features(names)
            epoch, correction, _, history = fit_mlp(train_x, train_y, val_x, val_residual, residual_units, score)
            record("MLP: " + " + ".join(names), correction, best_epoch=epoch, epochs_evaluated=len(history))

    table = pd.DataFrame(results).sort_values("mse")
    table.to_csv(output / "metrics.csv", index=False)
    np.savez(output / "predictions.npz", actual_tokens=target[~train_mask], base_prediction=base_val,
             training_oof_prediction=base_train, **corrections)
    plot_corrections(output, results)
    summary = {"base_model": "mlp_last_token", "train_rows": int(train_mask.sum()),
               "validation_rows": len(base_val), "folds": FOLDS, "group": "conversation_id",
               "seed": SEED, "base_epochs_per_fold": base_result["best_epoch"],
               "baseline_manifest_sha256": file_sha256(base / "manifest.json"),
               "baseline_predictions_sha256": baseline_predictions_hash,
               "crossfit_prediction_source_sha256": (
                   file_sha256(strong_ridge_from / "predictions.npz") if strong_ridge_from else None
               ),
               "code_sha256": file_sha256(Path(__file__)), "base_oof": score(target[train_mask], base_train),
               "validation_metrics": sorted(results, key=lambda row: row["mse"])}
    write_json(output / "summary.json", summary)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strong-ridge-from", type=Path,
                        help="Reuse an earlier report's cross-fit predictions for a stronger ridge-only check")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        run(args.data, args.base, args.output, args.strong_ridge_from)
