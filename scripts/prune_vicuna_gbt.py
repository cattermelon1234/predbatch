"""Compare train-ranked TreeSHAP subsets and correlation pruning on the pilot."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .export_vicuna_lmsys import file_sha256, write_json
from .train_vicuna_baselines import SEED, score
from .vicuna_training_data import load_labels, load_pooled_vectors

SPEARMAN_THRESHOLD = 0.95
LEAVES = 63


def rank_by_shap(train, target, groups, params, rounds, fraction):
    fit, held_out = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                         .split(train, target, groups))
    model = lgb.train({**params, "num_leaves": LEAVES, "feature_fraction": fraction},
                      lgb.Dataset(train[fit], target[fit], params=params), num_boost_round=rounds)
    selected = np.random.default_rng(SEED).choice(held_out, min(1000, len(held_out)), replace=False)
    contributions = model.predict(train[selected], pred_contrib=True)
    np.testing.assert_allclose(contributions.sum(axis=1), model.predict(train[selected], raw_score=True),
                               atol=1e-5, rtol=1e-6)
    shap = np.abs(contributions[:, :-1]).mean(axis=0)
    return np.argsort(-shap, kind="stable"), shap


def prune_correlated(train, order, names):
    sample = np.random.default_rng(SEED).choice(len(train), min(16_000, len(train)), replace=False)
    values = train[np.ix_(sample, order)]
    medians = np.nan_to_num(np.nanmedian(values, axis=0))
    ranks = rankdata(np.where(np.isnan(values), medians, values), axis=0).astype(np.float32)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(ranks, axis=0)
    ranks /= np.maximum(norms, 1e-8)
    corr = np.abs(ranks.T @ ranks)
    kept, dropped = [], []
    for current, index in enumerate(order):
        correlated = next((other for other in kept if corr[current, other] >= SPEARMAN_THRESHOLD), None)
        if not norms[current]:
            dropped.append({"feature": names[index], "reason": "constant on train sample"})
        elif correlated is not None:
            dropped.append({"feature": names[index], "retained_with": names[order[correlated]],
                            "absolute_spearman": float(corr[current, correlated])})
        else:
            kept.append(current)
    return order[kept], dropped


def plot(output, groups):
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 4.3), layout="constrained")
    for ax, (name, group) in zip(axes, groups.items()):
        rows = group["trials"]
        original = next(row for row in rows if row["selection"] == "all")
        ax.axhline(original["r2"], ls=":", color="black", label="All features")
        for selection, label in (("top_shap", "Top SHAP"), ("top_shap_pruned", "SHAP + correlation pruning")):
            if selection == "top_shap_pruned" and not group["dropped_due_to_correlation"]:
                continue
            chosen = [row for row in rows if row["selection"] == selection]
            ax.plot([row["features"] for row in chosen], [row["r2"] for row in chosen],
                    marker="o", label=label)
        ax.set(title=name, xscale="log", xlabel="Features retained", ylabel="Validation R²")
        ticks = [row["features"] for row in rows if row["selection"] == "top_shap"]
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.minorticks_off()
        ax.legend(fontsize="small")
    fig.suptitle("63-leaf LightGBM · rank and prune on train")
    fig.savefig(output / "gbt-feature-pruning.png", dpi=180)
    plt.close(fig)


def run(data, engineered, reference, output):
    labels = load_labels(data)
    ref = json.loads(reference.read_text())
    manifest = data / "manifest.json"
    source = json.loads(manifest.read_text())["source"]
    if (not source.get("pilot_selection") or set(labels["split"]) != {"train", "validation"}
            or ref["data_manifest_sha256"] != file_sha256(manifest)
            or ref["engineered_sha256"] != file_sha256(engineered)):
        raise ValueError("Expected the same completed pilot and engineered features as the original trees")
    train_mask = labels["split"].eq("train").to_numpy()
    y = labels["response_token_count"].to_numpy(dtype=np.float32)
    y_train, y_val = y[train_mask], y[~train_mask]
    groups = labels.loc[train_mask, "conversation_id"].to_numpy()
    params = {**ref["boosting_parameters"], "num_threads": 7}
    rounds, patience = ref["max_rounds"], ref["early_stop_rounds"]
    output.mkdir(parents=True)
    summaries = {}

    def compare(name, matrix, names, budgets, fraction):
        train, validation = matrix[train_mask], matrix[~train_mask]
        order, shap = rank_by_shap(train, y_train, groups, params, rounds, fraction)
        pruned, dropped = prune_correlated(train, order[:max(budgets)], names)
        variants = [("all", None, np.arange(len(names)))]
        for size in budgets:
            variants.extend((("top_shap", size, order[:size]), ("top_shap_pruned", size, pruned[:size])))
        rows, fitted, best = [], {}, None
        for method, size, indices in variants:
            indices = np.sort(indices)
            key = tuple(indices.tolist())
            if key not in fitted:
                tx, vx = train[:, indices], validation[:, indices]
                columns = [names[i] for i in indices]
                dtrain = lgb.Dataset(tx, y_train, feature_name=columns, params=params)
                dval = lgb.Dataset(vx, y_val, reference=dtrain)
                model = lgb.train({**params, "num_leaves": LEAVES, "feature_fraction": fraction},
                                  dtrain, num_boost_round=rounds, valid_sets=[dval],
                                  callbacks=[lgb.early_stopping(patience, verbose=False)])
                validation_score = score(y_val, np.maximum(model.predict(vx), 0))
                train_mse = float(np.mean((np.maximum(model.predict(tx), 0) - y_train) ** 2))
                fitted[key] = {"best_iteration": model.best_iteration, **validation_score,
                               "train_mse": train_mse}
                if best is None or validation_score["mse"] < best[0]:
                    best = (validation_score["mse"], method, size)
                    model.save_model(output / f"best_{name}.txt")
            row = {"selection": method, "requested_features": size, "features": len(indices),
                   **fitted[key], "columns": [names[i] for i in indices] if method != "all" else None}
            rows.append(row)
            print(json.dumps({"input": name, **{k: v for k, v in row.items() if k != "columns"}}), flush=True)
        summaries[name] = {"trials": rows, "best_selection": best[1], "best_requested_features": best[2],
                           "dropped_due_to_correlation": dropped,
                           "top_train_shap": [{"name": names[i], "mean_absolute_shap": float(shap[i])}
                                              for i in order[:20]]}
        write_json(output / "progress.json", summaries)

    with np.load(engineered, allow_pickle=False) as archive:
        keys = labels["conversation_id"] + ":" + labels["message_index"].astype(str)
        if not np.array_equal(keys.to_numpy(), archive["example_ids"]):
            raise ValueError("Engineered features do not align with labels")
        compare("engineered", archive["features"], archive["names"].tolist(), (8, 16, 32, 64, 153), 1.0)
    last = load_pooled_vectors(data, labels, "last_token")
    compare("last_token", last, [f"last_token_{i:04d}" for i in range(last.shape[1])],
            (32, 64, 128, 256, 512), 0.2)
    write_json(output / "summary.json", {
        "data_manifest_sha256": file_sha256(manifest), "engineered_sha256": file_sha256(engineered),
        "code_sha256": file_sha256(Path(__file__)), "seed": SEED, "leaves": LEAVES,
        "spearman_threshold": SPEARMAN_THRESHOLD,
        "ranking": "TreeSHAP on held-out training conversations; correlation on train only",
        "training_rows": len(y_train), "validation_rows": len(y_val), "results": summaries,
    })
    plot(output, summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--engineered", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    with threadpool_limits(limits=7):
        run(args.data, args.engineered, args.reference, args.output)
