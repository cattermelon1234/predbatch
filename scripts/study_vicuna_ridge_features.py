"""Measure how last-token hidden dimensions contribute to ridge prediction."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .export_vicuna_lmsys import file_sha256, write_json
from .train_vicuna_baselines import RIDGE_PENALTY, SEED, score
from .vicuna_training_data import load_labels, load_pooled_vectors

BUDGETS = (8, 32, 128, 512, 2048)
DROP_BUDGETS = (128, 512)
RANDOM_TRIALS = 5


def draw_plot(output, rows, full_r2):
    fig, (budget, ablation) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    series = {
        "largest ridge weights": "Top by ridge weight",
        "strongest marginal correlations": "Top by train correlation",
        "train PCA": "PCA",
    }
    for method, label in series.items():
        selected = [row for row in rows if row["method"] == method]
        budget.plot([row["dimensions"] for row in selected], [row["r2"] for row in selected],
                    marker="o", label=label)
    random = [[row["r2"] for row in rows if row["method"] == "random retained"
               and row["dimensions"] == k] for k in BUDGETS]
    budget.fill_between(BUDGETS, [min(run) for run in random], [max(run) for run in random],
                        alpha=0.2, color="gray")
    budget.plot(BUDGETS, [np.median(run) for run in random], color="gray", marker="o",
                label="Random median and range")
    budget.axhline(full_r2, color="black", ls=":", label="All 5,120 dimensions")
    budget.set(xscale="log", xlabel="Number of dimensions retained", ylabel="Validation R²",
               title="Predictive signal by feature budget")
    budget.set_xticks(BUDGETS, labels=[str(count) for count in BUDGETS])
    budget.legend(fontsize="small")

    x = np.arange(len(DROP_BUDGETS))
    top = [next(row["r2"] for row in rows if row["method"] == "drop top"
                and row["removed"] == k) for k in DROP_BUDGETS]
    random = [np.median([row["r2"] for row in rows if row["method"] == "drop random"
                         and row["removed"] == k]) for k in DROP_BUDGETS]
    ablation.bar(x - 0.18, np.array(top) - full_r2, width=0.36, label="Drop largest weights")
    ablation.bar(x + 0.18, np.array(random) - full_r2, width=0.36, label="Drop random (median)")
    ablation.axhline(0, color="black", lw=1)
    ablation.set(xticks=x, xticklabels=DROP_BUDGETS, xlabel="Number of dimensions removed",
                 ylabel="Change in validation R²", title="Refit after removing features")
    ablation.legend(fontsize="small")
    fig.savefig(output / "ridge-feature-ablation.png", dpi=180)
    plt.close(fig)


def run(data, baseline, output):
    labels = load_labels(data)
    if set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Expected the pilot's train and validation splits")
    train_mask = labels["split"].eq("train").to_numpy()
    lengths = labels["response_token_count"].to_numpy(dtype=np.float32)
    run_manifest = json.loads((baseline / "manifest.json").read_text())
    if run_manifest["data_manifest_sha256"] != file_sha256(data / "manifest.json"):
        raise ValueError("Baseline model belongs to another dataset")
    checkpoint = baseline / "ridge_last_token.npz"
    with np.load(checkpoint, allow_pickle=False) as saved:
        weights = saved["coefficients"]
        intercept = saved["intercept"]
        mean, scale = saved["feature_mean"], saved["feature_scale"]
        target_mean, target_scale = float(saved["target_mean"]), float(saved["target_scale"])

    matrix = load_pooled_vectors(data, labels, "last_token")
    train, validation = matrix[train_mask], matrix[~train_mask]
    del matrix
    for values in (train, validation):
        values -= mean
        values /= scale
    y_train = (lengths[train_mask] - target_mean) / target_scale
    y_val = lengths[~train_mask]

    def tokens(prediction):
        return np.maximum(prediction.astype(np.float64) * target_scale + target_mean, 0)

    original = tokens(validation @ weights + intercept)
    with np.load(baseline / "validation_predictions.npz", allow_pickle=False) as saved:
        keys = labels["conversation_id"] + ":" + labels["message_index"].astype(str)
        assert np.array_equal(keys[~train_mask].to_numpy(), saved["example_ids"])
        assert np.array_equal(y_val, saved["actual_tokens"])
        np.testing.assert_allclose(original, saved["ridge_last_token"], rtol=2e-5, atol=2e-3)
    full = score(y_val, original)
    width = train.shape[1]
    all_dims = np.arange(width)
    largest = np.argsort(-np.abs(weights), kind="stable")
    train_correlation = train.T @ y_train / len(y_train)
    strongest = np.argsort(-np.abs(train_correlation), kind="stable")
    rng = np.random.default_rng(SEED)
    output.mkdir(parents=True)
    rows = []

    def fit(train_x, train_y):
        model = Ridge(alpha=RIDGE_PENALTY * len(train_y), solver="lsqr", tol=1e-5)
        return model.fit(train_x, train_y)

    def record(method, train_x, val_x, **extra):
        result = {"method": method, "dimensions": train_x.shape[1],
                  **score(y_val, tokens(fit(train_x, y_train).predict(val_x))), **extra}
        rows.append(result)

    def select(method, dimensions, **extra):
        record(method, train[:, dimensions], validation[:, dimensions], **extra)

    for size in BUDGETS:
        select("largest ridge weights", largest[:size])
        select("strongest marginal correlations", strongest[:size])
        for trial in range(RANDOM_TRIALS):
            select("random retained", rng.choice(width, size, replace=False), trial=trial)
        print(f"Completed feature budget {size}", flush=True)

    for size in DROP_BUDGETS:
        select("drop top", np.setdiff1d(all_dims, largest[:size]), removed=size)
        for trial in range(3):
            removed = rng.choice(width, size, replace=False)
            select("drop random", np.setdiff1d(all_dims, removed), removed=size, trial=trial)
        print(f"Completed removal of {size} dimensions", flush=True)

    pca = PCA(n_components=128, svd_solver="randomized", random_state=SEED)
    projected = pca.fit_transform(train)
    val_projected = pca.transform(validation)
    for size in (8, 32, 128):
        # Keep the ridge penalty comparable by scaling principal components on train.
        component_scale = projected[:, :size].std(axis=0)
        record("train PCA", projected[:, :size] / component_scale,
               val_projected[:, :size] / component_scale,
               explained_feature_variance=float(pca.explained_variance_ratio_[:size].sum()))
    print("Completed train-only PCA comparison", flush=True)

    groups = labels.loc[train_mask, "conversation_id"].to_numpy()
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
                .split(train, y_train, groups))
    wa, wb = (fit(train[index], y_train[index]).coef_ for index in (a, b))
    top_a, top_b = (set(np.argsort(-np.abs(w))[:128]) for w in (wa, wb))
    stability = {"top_128_overlap": len(top_a & top_b),
                 "absolute_weight_spearman": float(spearmanr(np.abs(wa), np.abs(wb)).statistic)}
    top = [{"dimension": int(i), "standardized_weight": float(weights[i]),
            "train_correlation": float(train_correlation[i])} for i in largest[:20]]
    summary = {
        "train_rows": len(train), "validation_rows": len(validation), "seed": SEED,
        "data_manifest_sha256": file_sha256(data / "manifest.json"),
        "ridge_checkpoint_sha256": file_sha256(checkpoint), "code_sha256": file_sha256(Path(__file__)),
        "ridge_penalty_per_example": RIDGE_PENALTY, "full_last_token_ridge": full,
        "channel_ranking_stability_across_grouped_training_halves": stability,
        "top_channels_zero_based": top, "trials": rows,
    }
    write_json(output / "summary.json", summary)
    draw_plot(output, rows, full["r2"])
    print(json.dumps({"full": full, "stability": stability,
                      "top_weight_budgets": [r for r in rows if r["method"] == "largest ridge weights"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    with threadpool_limits(limits=6):
        run(args.data, args.baseline, args.output)
