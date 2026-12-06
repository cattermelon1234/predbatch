"""Test whether hidden-state deltas between layers add length information beyond layer 20.

Every feature set is trained from scratch on the ablation's train rows with the same Ridge and
MLP settings as `train.py`, selected on validation, and scored on validation and test. Paired
test comparisons are against the layer-20 head of the same model type.

Layer 0 is not offered: it is the embedding of the same final template token for every turn,
so a 0-to-20 delta equals layer 20 after the heads' mean-centering.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import feature_matrix, file_sha256, load_features, metrics, write_json, write_table
from .evaluate import paired_interval
from .train import fit_mlp, ridge_coefficients

BASELINE = "l20"
# name -> list of (sign, source, layer) terms per block; blocks are concatenated.
# Source "main" is the original ablation features; "raw" is a raw-block-40 extraction.
FEATURE_SETS = {
    "l20": [[(1, "main", 20)]],
    "d20_10": [[(1, "main", 20), (-1, "main", 10)]],
    "d30_20": [[(1, "main", 30), (-1, "main", 20)]],
    "l20+d20_10": [[(1, "main", 20)], [(1, "main", 20), (-1, "main", 10)]],
    "l20+d30_20": [[(1, "main", 20)], [(1, "main", 30), (-1, "main", 20)]],
    "r40": [[(1, "raw", 40)]],
    "d40r_20": [[(1, "raw", 40), (-1, "raw", 20)]],
    "l20+d40r_20": [[(1, "raw", 20)], [(1, "raw", 40), (-1, "raw", 20)]],
}


def load_sources(data, raw_data=None):
    manifest, rows = load_features(data)
    sources = {"main": (data, manifest)}
    if raw_data is not None:
        raw_manifest, _ = load_features(raw_data)
        if raw_manifest["rows_sha256"] != manifest["rows_sha256"]:
            raise ValueError("Raw-block features were extracted from different rows")
        if (
            not raw_manifest.get("raw_final")
            or raw_manifest["layers"]
            .get(str(raw_manifest["num_hidden_layers"]), {})
            .get("convention")
            != "post_block_residual"
        ):
            raise ValueError("--raw-data must come from `extract --raw-final`")
        sources["raw"] = (raw_data, raw_manifest)
    return sources, rows


def build(spec, sources, cache):
    """Assemble one feature set in float32 from the FP16 layer arrays."""
    blocks = []
    for terms in spec:
        total = None
        for sign, source, layer in terms:
            key = (source, layer)
            if key not in cache:
                directory, manifest = sources[source]
                cache[key] = np.asarray(feature_matrix(directory, manifest, layer), np.float32)
            total = sign * cache[key] if total is None else total + sign * cache[key]
        blocks.append(total)
    return np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]


def mlp_predict(state, x):
    hidden = np.maximum(x @ state["layers.0.weight"].numpy().T + state["layers.0.bias"].numpy(), 0)
    return (hidden @ state["layers.3.weight"].numpy().T + state["layers.3.bias"].numpy())[:, 0]


def run(
    data,
    output,
    raw_data=None,
    sets=None,
    widths=(128, 256),
    seeds=(42, 43, 44),
    device="cpu",
    epochs=100,
    patience=10,
    batch_size=128,
    dropout=0.25,
    ridge_penalty=0.01,
    ridge_iterations=2000,
    draws=1000,
):
    sources, rows = load_sources(data, raw_data)
    available = [
        name
        for name, spec in FEATURE_SETS.items()
        if all(source in sources for terms in spec for _, source, _ in terms)
    ]
    sets = list(sets or available)
    if unknown := set(sets) - FEATURE_SETS.keys():
        raise ValueError(f"Unknown feature sets: {sorted(unknown)}")
    if missing := set(sets) - set(available):
        raise ValueError(f"Feature sets need --raw-data: {sorted(missing)}")
    if BASELINE not in sets:
        sets.insert(0, BASELINE)
    if output.exists():
        raise FileExistsError("Choose a new delta output directory")
    masks = {
        s: np.array([row["split"] == s for row in rows]) for s in ("train", "validation", "test")
    }
    target = np.array([row["response_token_count"] for row in rows], dtype=np.float64)
    conversations = [
        row["conversation_id"] for row, keep in zip(rows, masks["test"], strict=True) if keep
    ]
    output.mkdir(parents=True)
    write_json(
        output / "settings.json",
        {
            "feature_sets": {name: FEATURE_SETS[name] for name in sets},
            "widths": list(widths),
            "seeds": list(seeds),
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "dropout": dropout,
            "ridge_penalty_per_example": ridge_penalty,
            "device": str(device),
            "sources": {
                name: {"path": str(path), "manifest_sha256": file_sha256(path / "manifest.json")}
                for name, (path, _) in sources.items()
            },
            "code_sha256": file_sha256(Path(__file__)),
        },
    )
    records, errors, cache = [], defaultdict(list), {}
    train_y = target[masks["train"]]
    for name in sets:
        x = build(FEATURE_SETS[name], sources, cache)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite features in {name}")
        train_x, val_x, test_x = (x[masks[s]] for s in ("train", "validation", "test"))
        mean = train_x.mean(axis=0, dtype=np.float64)
        scale = np.maximum(train_x.std(axis=0, dtype=np.float64), 1e-6)

        def score(
            model,
            predict,
            seconds,
            seed=None,
            extra=None,
            name=name,
            dims=x.shape[1],
            evaluation={"validation": val_x, "test": test_x},  # noqa: B006 - bound per set
        ):
            row = {"features": name, "dims": dims, "model": model, "seed": seed}
            for split, values in evaluation.items():
                estimate = np.maximum(predict(values), 0)
                result = metrics(target[masks[split]], estimate)
                row |= {f"{split}_{key}": value for key, value in result.items()}
                if split == "test":
                    errors[name, model].append(np.abs(estimate - target[masks["test"]]))
            records.append(row | {"seconds": seconds} | (extra or {}))
            write_table(output / "runs.csv", records)
            print(
                json.dumps(
                    {k: row[k] for k in ("features", "model", "seed")}
                    | {"val_mae": row["validation_mae"], "test_mae": row["test_mae"]}
                ),
                flush=True,
            )

        started = time.perf_counter()
        target_mean = float(train_y.mean())
        weight = (
            ridge_coefficients(
                (train_x - mean) / scale,
                train_y - target_mean,
                ridge_penalty,
                max_iterations=ridge_iterations,
            )
            / scale
        )
        bias = target_mean - mean @ weight
        score("ridge", lambda v, w=weight, b=bias: v @ w + b, time.perf_counter() - started)
        for width in widths:
            for seed in seeds:
                started = time.perf_counter()
                state, best_epoch, _ = fit_mlp(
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
                score(
                    f"mlp{width}",
                    lambda v, s=state: mlp_predict(s, v),
                    time.perf_counter() - started,
                    seed,
                    {"best_epoch": best_epoch},
                )

    summary = [_summarize(name, model, group) for (name, model), group in _group(records).items()]
    summary.sort(key=lambda row: (row["model"], row["test_mae"]))
    comparisons = []
    for (name, model), values in errors.items():
        if name == BASELINE:
            continue
        difference = np.mean(values, axis=0) - np.mean(errors[BASELINE, model], axis=0)
        interval = paired_interval(difference, conversations, draws)
        comparisons.append({"features": name, "model": model, **interval})
    comparisons.sort(key=lambda row: (row["model"], row["mae_delta"]))
    write_table(output / "summary.csv", summary)
    write_table(output / "paired_test_mae_vs_l20.csv", comparisons)
    write_json(
        output / "complete.json",
        {
            "runs": len(records),
            "baseline": BASELINE,
            "comparison": "Test MAE of the feature set minus layer 20 for the same model type, "
            "absolute errors averaged across seeds, resampling whole conversations. "
            "Negative favors the feature set.",
            "caution": "Exploratory: about 200 test conversations, no multiple-comparison "
            "correction. Treat differences inside roughly +/-5 tokens as unresolved.",
        },
    )
    print_report(summary, comparisons)


def _group(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["features"], row["model"]].append(row)
    return groups


def _summarize(name, model, group):
    result = {"features": name, "model": model, "dims": group[0]["dims"], "runs": len(group)}
    for split in ("validation", "test"):
        for metric in ("mae", "rmse", "r2", "spearman"):
            values = [
                row[f"{split}_{metric}"] for row in group if row[f"{split}_{metric}"] is not None
            ]
            result[f"{split}_{metric}"] = float(np.mean(values)) if values else None
            result[f"{split}_{metric}_std"] = float(np.std(values)) if values else None
    return result


def print_report(summary, comparisons):
    paired = {(row["features"], row["model"]): row for row in comparisons}
    print(
        f"\n{'features':<14} {'model':<8} {'val MAE':>8} {'test MAE':>9} {'test R2':>8} "
        f"{'vs l20':>8} {'95% CI':>17}"
    )
    for row in summary:
        delta = paired.get((row["features"], row["model"]))
        interval = (
            f"{delta['mae_delta_ci_low']:+.1f} to {delta['mae_delta_ci_high']:+.1f}"
            if delta
            else ""
        )
        r2 = "" if row["test_r2"] is None else f"{row['test_r2']:.3f}"
        print(
            f"{row['features']:<14} {row['model']:<8} {row['validation_mae']:>8.1f} "
            f"{row['test_mae']:>9.1f} {r2:>8} "
            f"{'' if not delta else format(delta['mae_delta'], '+.1f'):>8} {interval:>17}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("experiments/layer_ablation/artifacts/features")
    )
    parser.add_argument("--raw-data", type=Path, help="Output of `extract --raw-final`")
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/layer_ablation/artifacts/delta")
    )
    parser.add_argument("--sets", nargs="+", choices=tuple(FEATURE_SETS))
    parser.add_argument("--widths", type=int, nargs="+", default=(128, 256))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run(
        args.data,
        args.output,
        args.raw_data,
        args.sets,
        args.widths,
        args.seeds,
        device,
        args.epochs,
        args.patience,
        draws=args.bootstrap,
    )


if __name__ == "__main__":
    main()
