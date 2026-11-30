"""Compare pilot-only last-token heads with one, two, and three affine layers."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .export_vicuna_lmsys import file_sha256, write_json
from .train_vicuna_baselines import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, RIDGE_PENALTY, SEED, predict, score, standardize,
)
from .vicuna_training_data import load_labels, load_pooled_vectors

WIDTHS = (32, 128, 256)
DROPOUT = 0.25


def build_head(input_width, hidden_layers, hidden_width):
    layers = []
    for _ in range(hidden_layers):
        layers.extend((nn.Linear(input_width, hidden_width), nn.GELU(), nn.Dropout(DROPOUT)))
        input_width = hidden_width
    layers.append(nn.Linear(input_width, 1))
    return nn.Sequential(*layers)


def plot_curves(output, results):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.1), sharex=True, sharey=True,
                             layout="constrained")
    for ax, result in zip(axes.flat, results):
        history = result["history"]
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_mse"] for row in history], color="#217b99", label="Train")
        ax.plot(epochs, [row["val_mse"] for row in history], color="#c86730", label="Validation")
        ax.axvline(result["best_epoch"], color="gray", ls=":", linewidth=1)
        ax.set_title(result["model"])
        ax.set_xticks((1, 4, 8, 12))
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    axes[0, 0].legend(loc="best")
    fig.suptitle("Last-token head sweep · lower token MSE is better")
    fig.supxlabel("Epoch (dotted line marks lowest validation MSE)")
    fig.supylabel("MSE (tokens²)")
    fig.savefig(output / "mlp-train-validation.png", dpi=180)
    plt.close(fig)


def plot_filtered_validation(output, results, actual, prediction):
    ranked = sorted(results, key=lambda result: result["best"]["val_r2"])
    best = min(results, key=lambda result: result["best"]["val_mse"])
    sample = f"Filtered pilot validation · {len(actual):,} responses · Exactly one-token replies excluded"
    names = [result["model"] for result in ranked]
    values = [result["best"]["val_r2"] for result in ranked]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    colors = ["#147c66" if result is best else "#5c7490" for result in ranked]
    ax.scatter(values, names, s=54, color=colors, zorder=3)
    for name, value in zip(names, values):
        ax.annotate(f"{value:.4f}", (value, name), xytext=(8, 0), textcoords="offset points", va="center")
    ax.margins(x=0.18, y=0.12)
    ax.grid(axis="x", color="#e2e8ef")
    ax.set_xlabel("Validation R²")
    ax.set_title(sample, loc="left", fontsize=10, color="#4a5a6b")
    fig.suptitle("Last-token head comparison", fontsize=16, fontweight="bold")
    fig.savefig(output / "validation-r2.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3), layout="constrained")
    full_limit = int(np.ceil(max(actual.max(), prediction.max()) / 100)) * 100
    detail_limit = int(np.ceil(np.percentile(actual, 90) / 100)) * 100
    for ax, limit, title in zip(axes, (full_limit, detail_limit),
                                ("Full validation range", f"Detail up to {detail_limit:,} tokens")):
        ax.scatter(actual, prediction, s=8, alpha=0.24, color="#166591", linewidths=0)
        ax.plot([0, limit], [0, limit], "--", color="#ac531f", lw=1.4, label="Perfect prediction")
        ax.set(xlim=(-0.015 * limit, limit), ylim=(-0.015 * limit, limit),
               xlabel="Actual response length (tokens)", title=title)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#e2e8ef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Predicted response length (tokens)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Actual vs. predicted response length", fontsize=16, fontweight="bold")
    fig.supxlabel(f"{sample}\n{best['model']} · R² {best['best']['val_r2']:.3f} · MAE {best['best']['val_mae']:.1f} tokens",
                  fontsize=10, color="#4a5a6b")
    fig.savefig(output / "actual-vs-predicted.png", dpi=180)
    plt.close(fig)


def run(data, output, exclude_one_token=False):
    source = json.loads((data / "manifest.json").read_text())["source"]
    labels = load_labels(data)
    if not source.get("pilot_selection") or set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Use the completed 10% pilot")
    original_counts = labels["split"].value_counts().to_dict()
    if exclude_one_token:
        labels = labels.loc[labels["response_token_count"].ne(1)]
    train_mask = labels["split"].eq("train").to_numpy()
    y = labels["response_token_count"].to_numpy(dtype=np.float32)
    y_train, y_val = y[train_mask], y[~train_mask]
    mu, sigma = float(y_train.mean()), float(y_train.std())
    target = torch.from_numpy((y_train - mu) / sigma)
    train_x, val_x, mean, scale = standardize(load_pooled_vectors(data, labels, "last_token"), train_mask)

    def decode(value):
        return np.maximum(value.astype(np.float64) * sigma + mu, 0)

    output.mkdir(parents=True)
    results = []
    best_prediction = None
    best_validation_mse = np.inf
    if exclude_one_token:
        ridge = Ridge(alpha=RIDGE_PENALTY * len(y_train), solver="lsqr", tol=1e-5)
        ridge.fit(train_x.numpy(), target.numpy())
        best_prediction = decode(ridge.predict(val_x.numpy()))
        ridge_validation = score(y_val, best_prediction)
        best_validation_mse = ridge_validation["mse"]
        ridge_metrics = {
            "train_mse": float(np.mean((decode(ridge.predict(train_x.numpy())) - y_train) ** 2)),
            **{f"val_{metric}": value for metric, value in ridge_validation.items()},
        }
        results.append({"model": "Ridge", "parameters": train_x.shape[1] + 1,
                        "best_epoch": None, "best": ridge_metrics, "final": ridge_metrics})
        np.savez(output / "ridge.npz", coefficients=ridge.coef_, intercept=ridge.intercept_,
                 feature_mean=mean.numpy(), feature_scale=scale.numpy(), target_mean=mu, target_scale=sigma)
        print(json.dumps({"model": "Ridge", "best": ridge_metrics}), flush=True)
    architectures = [(0, 0), *((layers, width) for layers in (1, 2) for width in WIDTHS)]
    for hidden_layers, width in architectures:
        name = "1-layer linear" if not hidden_layers else f"{hidden_layers+1} layers, width {width}"
        torch.manual_seed(SEED)
        head = build_head(train_x.shape[1], hidden_layers, width)
        batches = DataLoader(TensorDataset(train_x, target), batch_size=BATCH_SIZE, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED))
        optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        history, best = [], None
        for epoch in range(1, EPOCHS + 1):
            head.train()
            for x, y_batch in batches:
                optimizer.zero_grad()
                loss = (head(x).squeeze(-1) - y_batch).square().mean()
                loss.backward()
                optimizer.step()
            train_pred = decode(predict(head, train_x))
            val_pred = decode(predict(head, val_x))
            val = score(y_val, val_pred)
            row = {"epoch": epoch, "train_mse": float(np.mean((train_pred - y_train) ** 2)),
                   "val_mse": val["mse"], "val_r2": val["r2"], "val_mae": val["mae"]}
            history.append(row)
            if best is None or row["val_mse"] < best["val_mse"]:
                best = row
                state = {key: value.detach().clone() for key, value in head.state_dict().items()}
            if exclude_one_token and row["val_mse"] < best_validation_mse:
                best_validation_mse, best_prediction = row["val_mse"], val_pred
        result = {"model": name, "affine_layers": hidden_layers + 1, "hidden_width": width,
                  "parameters": sum(p.numel() for p in head.parameters()),
                  "best_epoch": best["epoch"], "best": best, "final": history[-1], "history": history}
        results.append(result)
        torch.save({"state_dict": state, "hidden_layers": hidden_layers, "hidden_width": width,
                    "dropout": DROPOUT, "feature_mean": mean, "feature_scale": scale,
                    "target_mean": mu, "target_scale": sigma},
                   output / f"layers{hidden_layers+1}_width{width}.pt")
        write_json(output / "progress.json", results)
        print(json.dumps({"model": name, "best": best, "final": history[-1]}), flush=True)

    summary = {"data_manifest_sha256": file_sha256(data / "manifest.json"),
               "code_sha256": file_sha256(Path(__file__)), "train_rows": len(y_train),
               "validation_rows": len(y_val), "seed": SEED, "epochs": EPOCHS,
               "dropout_hidden": DROPOUT, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
               "optimizer": "AdamW", "weight_decay": 0.01, "architectures": results}
    if exclude_one_token:
        winner = min(results, key=lambda result: result["best"]["val_mse"])
        summary.update({"excluded_response_token_count": 1, "unfiltered_split_rows": original_counts,
                        "ridge_penalty_per_example": RIDGE_PENALTY, "best_model": winner["model"]})
        np.savez(output / "best_validation_predictions.npz", actual_tokens=y_val, predicted_tokens=best_prediction)
        plot_filtered_validation(output, results, y_val, best_prediction)
    write_json(output / "summary.json", summary)
    table = [{"model": row["model"], "parameters": row["parameters"], **row["best"],
              "final_train_mse": row["final"]["train_mse"], "final_val_mse": row["final"]["val_mse"]}
             for row in results]
    pd.DataFrame(table).sort_values("val_mse").to_csv(output / "metrics.csv", index=False)
    plot_curves(output, [result for result in results if "history" in result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclude-one-token", action="store_true", help="Exclude recorded one-token replies")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    torch.set_num_threads(7)
    with threadpool_limits(limits=7):
        run(args.data, args.output, exclude_one_token=args.exclude_one_token)
