"""Score two length-predictor heads on the same rows, each with its own feature export."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_vicuna_lmsys import file_sha256, write_json
from .prediction_report import average_ranks, pearson

KEY = ("conversation_id", "message_index")


def load_rows(directory, split):
    """Return the split's feature matrix, labels, and manifest from either export schema."""
    from .train_vicuna_full import load_split

    manifest = json.loads((directory / "manifest.json").read_text())
    features, lengths = load_split(directory, manifest, split)
    with (directory / manifest["splits"][split]["labels"]).open(newline="") as stream:
        keys = [
            (row["conversation_id"], int(row["message_index"])) for row in csv.DictReader(stream)
        ]
    if len(keys) != len(lengths) or len(set(keys)) != len(keys):
        raise ValueError(f"{directory}: labels must have one unique row per feature")
    return features, lengths, keys, manifest


def align(baseline_keys, candidate_keys):
    """Map candidate rows onto baseline order; both exports must cover the same turns."""
    if set(baseline_keys) != set(candidate_keys):
        missing = len(set(baseline_keys) ^ set(candidate_keys))
        raise ValueError(f"Exports cover different turns ({missing} keys differ)")
    position = {key: index for index, key in enumerate(candidate_keys)}
    return np.array([position[key] for key in baseline_keys])


def load_head(path, hidden_size):
    """Load a Linear-ReLU-Linear head, accepting the bundled `layers.2.*` naming."""
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as checkpoint:
        metadata = checkpoint.metadata() or {}
        weights = {key: checkpoint.get_tensor(key).astype(np.float64) for key in checkpoint.keys()}
    output = 3 if "layers.3.weight" in weights else 2
    first, bias = weights["layers.0.weight"], weights["layers.0.bias"]
    final, final_bias = weights[f"layers.{output}.weight"], weights[f"layers.{output}.bias"]
    if first.shape[1] != hidden_size or final.shape != (1, first.shape[0]):
        raise ValueError(f"{path}: head shape does not match {hidden_size}-wide features")
    return (first, bias, final, final_bias), metadata


def predict(features, head, rows=8192):
    first, bias, final, final_bias = head
    outputs = []
    for start in range(0, len(features), rows):
        values = np.asarray(features[start : start + rows], dtype=np.float64)
        outputs.append((np.maximum(values @ first.T + bias, 0) @ final.T + final_bias)[:, 0])
    # Same floor as training and serving metrics.
    return np.maximum(np.concatenate(outputs), 0)


def metrics(actual, estimate):
    actual = actual.astype(np.float64)
    error = estimate - actual
    mse = float(np.mean(error**2))
    variance = float(np.var(actual))
    return {
        "mae": float(np.abs(error).mean()),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": 1 - mse / variance if variance else None,
        "pearson": pearson(estimate.tolist(), actual.tolist()),
        "spearman": pearson(average_ranks(estimate.tolist()), average_ranks(actual.tolist())),
    }


def paired_interval(differences, conversations, draws, seed=42):
    """Bootstrap whole conversations, keeping the turn-weighted mean as the estimand."""
    identifiers, codes = np.unique(np.asarray(conversations), return_inverse=True)
    totals = np.bincount(codes, weights=differences, minlength=len(identifiers))
    counts = np.bincount(codes, minlength=len(identifiers))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        chosen = rng.integers(0, len(identifiers), len(identifiers))
        estimates.append(totals[chosen].sum() / counts[chosen].sum())
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "mean": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "conversations": len(identifiers),
        "draws": draws,
    }


def compare(baseline, candidate, split="validation", draws=1000):
    base_x, base_y, base_keys, base_manifest = load_rows(baseline["data"], split)
    cand_x, cand_y, cand_keys, cand_manifest = load_rows(candidate["data"], split)
    for key in ("model", "model_revision"):
        if base_manifest.get(key) != cand_manifest.get(key):
            raise ValueError(f"Feature exports differ in {key}")
    order = align(base_keys, cand_keys)
    if not np.array_equal(base_y, cand_y[order]):
        raise ValueError("Exports disagree on response lengths for the same turns")
    results, absolute = {}, {}
    for name, spec, features, manifest, rows in (
        ("baseline", baseline, base_x, base_manifest, None),
        ("candidate", candidate, cand_x, cand_manifest, order),
    ):
        head, metadata = load_head(spec["checkpoint"], features.shape[1])
        estimate = predict(features, head)
        if rows is not None:
            estimate = estimate[rows]
        absolute[name] = np.abs(estimate - base_y)
        results[name] = {
            "checkpoint": str(spec["checkpoint"]),
            "checkpoint_sha256": file_sha256(spec["checkpoint"]),
            "checkpoint_metadata": metadata,
            "data": str(spec["data"]),
            "data_manifest_sha256": file_sha256(spec["data"] / "manifest.json"),
            "hidden_layer": manifest.get("hidden_layer"),
            "feature_convention": manifest.get("feature_convention", "final RMSNorm (legacy)"),
            **metrics(base_y, estimate),
        }
    conversations = [key[0] for key in base_keys]
    return {
        "split": split,
        "rows": len(base_y),
        "baseline": results["baseline"],
        "candidate": results["candidate"],
        "candidate_minus_baseline_absolute_error": paired_interval(
            absolute["candidate"] - absolute["baseline"], conversations, draws
        ),
        "note": "Negative paired error favors the candidate. Both heads chose their epoch on "
        "the validation split, so validation scores are optimistic for both.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-data", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="validation", choices=("train", "validation"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.output.exists():
        parser.error(f"{args.output} exists; choose a new path")
    result = compare(
        {"data": args.baseline_data, "checkpoint": args.baseline_checkpoint},
        {"data": args.candidate_data, "checkpoint": args.candidate_checkpoint},
        args.split,
        args.bootstrap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(
        f"{'head':<10} {'layer':>6} {'MAE':>8} {'RMSE':>8} {'R2':>7} {'Pearson':>8} {'Spearman':>9}"
    )
    for name in ("baseline", "candidate"):
        row = result[name]
        layer = row["hidden_layer"] or "final"
        print(
            f"{name:<10} {layer:>6} {row['mae']:>8.2f} {row['rmse']:>8.2f} {row['r2']:>7.4f} "
            f"{row['pearson']:>8.4f} {row['spearman']:>9.4f}"
        )
    delta = result["candidate_minus_baseline_absolute_error"]
    print(
        f"Paired MAE change {delta['mean']:+.2f} tokens "
        f"(95% CI {delta['ci_low']:+.2f} to {delta['ci_high']:+.2f}, "
        f"{delta['conversations']:,} conversations, {result['rows']:,} turns)"
    )


if __name__ == "__main__":
    main()
