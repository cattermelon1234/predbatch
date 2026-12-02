"""Evaluate frozen configurations on held-out conversations and make comparison plots."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import (
    feature_matrix,
    file_sha256,
    load_features,
    metrics,
    read_json,
    write_json,
    write_table,
)
from .train import aggregate, predict_checkpoint


def paired_interval(differences, conversation_ids, draws=1000, seed=42):
    """Bootstrap whole conversations, retaining the turn-weighted MAE estimand."""
    identifiers = sorted(set(conversation_ids))
    positions = {identifier: i for i, identifier in enumerate(identifiers)}
    codes = np.array([positions[identifier] for identifier in conversation_ids])
    totals = np.bincount(codes, weights=differences, minlength=len(identifiers))
    counts = np.bincount(codes, minlength=len(identifiers))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        selected = rng.integers(0, len(identifiers), len(identifiers))
        estimates.append(float(totals[selected].sum() / counts[selected].sum()))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "mae_delta": float(np.mean(differences)),
        "mae_delta_ci_low": float(low),
        "mae_delta_ci_high": float(high),
        "conversations": len(identifiers),
    }


def plot_summary(summary, output, reference_layer):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({row["model"] for row in summary if row["layer"] is not None})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, label in zip(
        axes,
        ("mae", "r2", "spearman"),
        ("MAE (tokens; lower is better)", "R²", "Spearman correlation"),
        strict=True,
    ):
        for model in models:
            group = sorted(
                (row for row in summary if row["model"] == model), key=lambda row: row["layer"]
            )
            values = [np.nan if row[metric] is None else row[metric] for row in group]
            errors = [0 if row[metric + "_std"] is None else row[metric + "_std"] for row in group]
            ax.errorbar(
                [row["layer"] for row in group],
                values,
                yerr=errors,
                marker="o",
                capsize=3,
                label=model,
            )
        prompt = next(row for row in summary if row["model"] == "prompt_length")
        if prompt[metric] is not None:
            ax.axhline(prompt[metric], color="gray", linestyle="--", label="Prompt length")
        ax.set(xlabel="Layer (0 = embedding)", ylabel=label)
        ax.set_xticks(sorted({row["layer"] for row in summary if row["layer"] is not None}))
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle(
        f"Held-out layer ablation · layer {reference_layer} is after final RMSNorm\n"
        "Error bars show variation across training seeds, not sampling uncertainty",
        fontsize=11,
    )
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.svg")
    plt.close(fig)


def evaluate(data, models, output, device="cpu", draws=1000, reference_model="mlp128", plots=True):
    manifest, rows = load_features(data)
    training = read_json(models / "manifest.json")
    if not (models / "complete.json").exists():
        raise ValueError("Training must complete before held-out evaluation")
    digest = file_sha256(data / "manifest.json")
    if training["feature_manifest_sha256"] != digest:
        raise ValueError("Training and evaluation feature manifests differ")
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    selected = np.array([row["split"] == "test" for row in rows])
    if not selected.any():
        raise ValueError("No held-out test conversations")
    target = np.array([row["response_token_count"] for row in rows], dtype=np.float64)[selected]
    conversations = [row["conversation_id"] for row in rows if row["split"] == "test"]
    reference = (reference_model, manifest["num_hidden_layers"])
    if not any((item["model"], item["layer"]) == reference for item in training["artifacts"]):
        raise ValueError(
            "Reference model at the final layer was not trained; set --reference-model"
        )
    if output.exists():
        raise FileExistsError("Choose a new evaluation output directory")
    output.mkdir(parents=True)
    records, predictions, errors = [], {}, defaultdict(list)
    matrix, current_layer = None, object()
    prompt = np.array([row["prompt_token_count"] for row in rows], dtype=np.float32)[:, None]
    for info in training["artifacts"]:
        checkpoint = models / info["checkpoint"]
        if file_sha256(checkpoint) != info["sha256"]:
            raise ValueError(f"Trained checkpoint changed: {checkpoint}")
        if info["layer"] is None:
            inputs = prompt[selected]
        else:
            if current_layer != info["layer"]:
                matrix = feature_matrix(data, manifest, info["layer"])
                current_layer = info["layer"]
            inputs = np.asarray(matrix[selected], dtype=np.float32)
        prediction = predict_checkpoint(checkpoint, inputs, device)
        records.append(
            {
                **{key: info[key] for key in ("id", "model", "layer", "seed", "parameters")},
                **metrics(target, prediction),
            }
        )
        predictions[info["id"]] = prediction
        errors[info["model"], info["layer"]].append(np.abs(prediction - target))
    reference_errors = np.mean(errors[reference], axis=0)
    comparisons = []
    for (model, layer), values in errors.items():
        comparisons.append(
            {
                "model": model,
                "layer": layer,
                **paired_interval(np.mean(values, axis=0) - reference_errors, conversations, draws),
            }
        )
    summary = aggregate(records)
    write_table(output / "test_runs.csv", records)
    write_table(output / "test_summary.csv", summary)
    write_table(output / "paired_mae_vs_final_mlp.csv", comparisons)
    np.savez_compressed(
        output / "test_predictions.npz",
        actual=target,
        conversation_ids=np.asarray(conversations, dtype=str),
        **predictions,
    )
    write_json(
        output / "evaluation.json",
        {
            "training_manifest_sha256": file_sha256(models / "manifest.json"),
            "feature_manifest_sha256": digest,
            "configuration_selected_on_validation": training["selected_configuration"],
            "reference": {"model": reference[0], "layer": reference[1]},
            "bootstrap_draws": draws,
            "bootstrap_seed": 42,
            "comparison": "Difference of absolute errors averaged across seeds, "
            "resampling whole conversations; negative favors the candidate.",
            "caution": "Intervals are exploratory and not adjusted for multiple comparisons. "
            "Do not select configurations or tune settings from this test report.",
        },
    )
    if plots:
        plot_summary(summary, output, manifest["num_hidden_layers"])
    print(
        f"Evaluated {len(summary)} configurations on {len(set(conversations))} test conversations"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("experiments/layer_ablation/artifacts/features")
    )
    parser.add_argument(
        "--models", type=Path, default=Path("experiments/layer_ablation/artifacts/models")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/layer_ablation/artifacts/evaluation")
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--reference-model", default="mlp128")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    evaluate(
        args.data,
        args.models,
        args.output,
        args.device,
        args.bootstrap,
        args.reference_model,
        not args.no_plots,
    )


if __name__ == "__main__":
    main()
