"""Compare LightGBM and dropout using saved Vicuna pilot features."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from . import train_vicuna_baselines as baselines
from .export_vicuna_lmsys import file_sha256, write_json
from .train_vicuna_baselines import SEED, score, standardize
from .vicuna_training_data import load_labels, load_pooled_vectors

THREADS = 8
ROUNDS = 250


def explain(model, features, names, output):
    """LightGBM's TreeSHAP values are in predicted token units."""
    rng = np.random.default_rng(SEED)
    selected = rng.choice(len(features), min(700, len(features)), replace=False)
    x = features[selected]
    contributions = model.predict(x, pred_contrib=True)
    np.testing.assert_allclose(contributions.sum(axis=1), model.predict(x, raw_score=True),
                               rtol=1e-6, atol=1e-5)
    values = contributions[:, :-1]
    importance = np.abs(values).mean(axis=0)
    top = np.argsort(importance)[-18:]
    display = [names[i] for i in top]
    fig, (bars, swarm) = plt.subplots(1, 2, figsize=(13, 6.6), layout="constrained",
                                     gridspec_kw={"width_ratios": [1, 1.35]})
    bars.barh(display, importance[top], color="#297a9c")
    bars.set(xlabel="Mean absolute SHAP value (tokens)", title="Feature contributions")
    for row, feature in enumerate(top):
        color = rankdata(x[:, feature], nan_policy="omit") / len(x)
        dots = swarm.scatter(values[:, feature], row + rng.uniform(-0.32, 0.32, len(x)),
                             c=color, cmap="coolwarm", vmin=0, vmax=1, s=8, alpha=0.55,
                             linewidths=0)
    swarm.axvline(0, color="black", lw=0.8)
    swarm.set(yticks=np.arange(len(top)), yticklabels=[], xlabel="Signed SHAP value (tokens)",
              title="Contribution across validation examples")
    fig.colorbar(dots, ax=swarm, label="Feature value percentile")
    fig.savefig(output / "engineered-treeshap.png", dpi=180)
    plt.close(fig)
    return [{"feature": names[i], "mean_absolute_shap": float(importance[i])} for i in top[::-1]]


def dropout_comparison(train_x, val_x, y_train, y_val):
    mean, scale = float(y_train.mean()), float(y_train.std())
    scaled = torch.from_numpy((y_train - mean) / scale)
    def to_tokens(values):
        return np.maximum(values.astype(np.float64) * scale + mean, 0)

    original = baselines.DROPOUT
    results = []
    try:
        for dropout in (0.0, 0.1, 0.25):
            baselines.DROPOUT = dropout
            epoch, prediction, _, _ = baselines.fit_mlp(train_x, scaled, val_x, y_val, to_tokens, score)
            result = {"dropout": dropout, "best_epoch": epoch, **score(y_val, prediction)}
            results.append(result)
            print("Dropout:", json.dumps(result), flush=True)
    finally:
        baselines.DROPOUT = original
    return results


def run(data, engineered, output):
    labels = load_labels(data)
    if set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Expected pilot train and validation only")
    train_mask = labels["split"].eq("train").to_numpy()
    target = labels["response_token_count"].to_numpy(dtype=np.float32)
    train_y, val_y = target[train_mask], target[~train_mask]
    output.mkdir(parents=True)

    params = {"objective": "regression", "metric": "l2", "verbosity": -1,
              "num_threads": THREADS, "seed": SEED, "deterministic": True,
              "force_col_wise": True, "max_bin": 31, "learning_rate": 0.08,
              "min_data_in_leaf": 80, "lambda_l2": 1.0}
    results, predictions = [], {}

    def compare(label, matrix, names, leaves, *, fraction=1.0):
        train, validation = matrix[train_mask], matrix[~train_mask]
        dtrain = lgb.Dataset(train, train_y, feature_name=names, params=params)
        dval = lgb.Dataset(validation, val_y, reference=dtrain)
        best = None
        for capacity in leaves:
            model_name = f"{label}_{capacity}leaves"
            started = time.perf_counter()
            model = lgb.train({**params, "num_leaves": capacity, "feature_fraction": fraction},
                              dtrain, num_boost_round=ROUNDS, valid_sets=[dval],
                              callbacks=[lgb.early_stopping(25, verbose=False)])
            prediction = np.maximum(model.predict(validation), 0)
            result = {"model": model_name, "feature_count": len(names), "leaves": capacity,
                      "best_iteration": model.best_iteration, **score(val_y, prediction),
                      "train_mse": score(train_y, np.maximum(model.predict(train), 0))["mse"],
                      "seconds": time.perf_counter() - started}
            model.save_model(output / f"{model_name}.txt")
            predictions[model_name] = prediction.astype(np.float32)
            results.append(result)
            write_json(output / "metrics.json", sorted(results, key=lambda row: row["mse"]))
            print(json.dumps(result), flush=True)
            if best is None or result["mse"] < best[0]["mse"]:
                best = (result, model)
        return best

    prompt = labels[["prompt_token_count"]].to_numpy(dtype=np.float32)
    compare("prompt_only", prompt, ["prompt_tokens"], (15,))
    last = load_pooled_vectors(data, labels, "last_token")
    last_names = [f"last_token_{i:04d}" for i in range(last.shape[1])]
    compare("last_token", last, last_names, (15, 31, 63), fraction=0.2)

    train_x, val_x, mean, scale = standardize(last, train_mask)
    dropout = dropout_comparison(train_x, val_x, train_y, val_y)
    write_json(output / "dropout.json", dropout)
    pca = PCA(n_components=128, svd_solver="randomized", random_state=SEED)
    latent = np.empty((len(labels), 128), dtype=np.float32)
    latent[train_mask] = pca.fit_transform(train_x.numpy())
    latent[~train_mask] = pca.transform(val_x.numpy())
    del train_x, val_x
    np.savez(output / "last_token_pca.npz", feature_mean=mean.numpy(), feature_scale=scale.numpy(),
             pca_mean=pca.mean_, components=pca.components_)
    pc_names = [f"last_token_pc{i+1:03d}" for i in range(latent.shape[1])]
    compare("last_token_pca", latent, pc_names, (31,))

    for pool in ("last8_pool", "last32_pool", "mean_pool"):
        vectors = load_pooled_vectors(data, labels, pool)
        compare(pool, vectors, [f"{pool}_{i:04d}" for i in range(vectors.shape[1])],
                (31,), fraction=0.2)
        del vectors

    print("Waiting for engineered features if still being built.", flush=True)
    for _ in range(180):
        if engineered.is_file():
            break
        time.sleep(5)
    with np.load(engineered, allow_pickle=False) as archive:
        keys = labels["conversation_id"] + ":" + labels["message_index"].astype(str)
        if not np.array_equal(keys.to_numpy(), archive["example_ids"]):
            raise ValueError("Engineered feature rows do not align with labels")
        x, names = archive["features"], archive["names"].tolist()
    best, engine = compare("engineered", x, names, (15, 63))
    top = explain(engine, x[~train_mask], names, output)
    write_json(output / "engineered-shap.json", {"model": best["model"], "top_features": top})
    compare("pca_plus_engineered", np.column_stack([latent, x]), pc_names + names, (15, 63))
    compare("last_token_plus_engineered", np.column_stack([last, x]), last_names + names,
            (31,), fraction=0.2)
    del last

    families = {"prompt": ("prompt_tokens", "valid_tail_tokens"), "pooled_stats": ("pool_",),
                "trajectories": ("trace_",), "rolling_and_ewma": ("rolling_", "ewma_")}
    for family, prefixes in families.items():
        kept = [i for i, name in enumerate(names) if not name.startswith(prefixes)]
        compare("engineered_without_" + family, x[:, kept], [names[i] for i in kept], (best["leaves"],))

    ordered = sorted(results, key=lambda row: row["mse"])
    pd.DataFrame(ordered).to_csv(output / "metrics.csv", index=False)
    np.savez(output / "validation_predictions.npz", actual_tokens=val_y, **predictions)
    write_json(output / "summary.json", {
        "training_rows": len(train_y), "validation_rows": len(val_y),
        "data_manifest_sha256": file_sha256(data / "manifest.json"),
        "engineered_sha256": file_sha256(engineered),
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ("train_vicuna_gbt.py", "build_vicuna_gbt_features.py", "train_vicuna_baselines.py")},
        "versions": {name: version(name) for name in ("lightgbm", "scikit-learn", "numpy", "torch")},
        "boosting_parameters": params, "max_rounds": ROUNDS, "early_stop_rounds": 25,
        "engineered_count": len(names), "engineered_shap_model": best["model"],
        "engineered_shap": top, "dropout": dropout, "validation_metrics": ordered,
    })
    print(pd.DataFrame(ordered).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--engineered", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    torch.set_num_threads(THREADS)
    with threadpool_limits(limits=THREADS):
        run(args.data, args.engineered, args.output)
