"""Prepare a fixed permutation of logged MLP scores and verify the control run."""

import argparse
import json
import math
import random
from hashlib import sha256
from pathlib import Path

from examples.length_aware.oracle_replay import prepare_replay
from scripts.export_vicuna_lmsys import write_json
from scripts.prediction_report import load_records, pearson

RUN_SEED = 42
SHUFFLE_SEED = 6800
OUTPUT_CAP = 2048


def prepare(dataset, reference, prediction_log, output):
    # Reuse the live benchmark's selection and confirm prompt order and token counts.
    document = prepare_replay(dataset, reference, RUN_SEED, OUTPUT_CAP)
    reference_run = json.loads(reference.read_text())
    if (
        reference_run.get("scheduler") != "lease-mlp"
        or document["num_prompts"] != 200
        or document["request_rate"] != 2.0
        or document["burstiness"] != 1.0
    ):
        raise ValueError("Expected the 200-request, seed-42 MLP lease reference")
    if int(reference_run.get("lease_iterations", 8)) != 8:
        raise ValueError("The reference must use an eight-step lease")

    keys = document["ordered_prompt_keys"]
    measured = {row["prompt_key"]: row for row in load_records(prediction_log)}
    if measured.keys() != set(keys):
        raise ValueError("Prediction log does not cover exactly the reference prompts")

    scores = {}
    for key, prompt_tokens in zip(keys, document["input_lens"], strict=True):
        row = measured[key]
        score = row["predicted"]
        if (
            type(score) is not int
            or not 1 <= score <= OUTPUT_CAP
            or row["prompt_tokens"] != prompt_tokens
            or row["output_tokens"] != document["lengths"][key]
        ):
            raise ValueError("Prediction log and saved MLP benchmark disagree")
        scores[key] = score

    donor_keys = keys.copy()
    rng = random.Random(SHUFFLE_SEED)
    while any(a == b for a, b in zip(keys, donor_keys, strict=True)):
        rng.shuffle(donor_keys)

    document["reference_output_lengths"] = [document["lengths"][key] for key in keys]
    document["source_prediction_log_sha256"] = sha256(prediction_log.read_bytes()).hexdigest()
    document["label"] = "MLP scores permuted across distinct prompts, not true lengths"
    document["shuffle_seed"] = SHUFFLE_SEED
    document["donor_prompt_keys"] = dict(zip(keys, donor_keys, strict=True))
    document["lengths"] = dict(zip(keys, (scores[key] for key in donor_keys), strict=True))
    write_json(output, document)


def audit(lookup, result, prediction_log):
    document = json.loads(lookup.read_text())
    run = json.loads(result.read_text())
    keys = document["ordered_prompt_keys"]
    if (
        run.get("scheduler") != "lease-mlp-shuffled"
        or run.get("completed") != len(keys)
        or run.get("failed") != 0
        or run.get("input_lens") != document["input_lens"]
        or run.get("request_rate") != document["request_rate"]
        or run.get("burstiness") != document["burstiness"]
        or int(run.get("lease_iterations", 0)) != 8
        or int(run.get("shuffle_seed", 0)) != document["shuffle_seed"]
        or int(run.get("output_cap", 0)) != document["output_cap"]
    ):
        raise ValueError("Shuffled result differs from the intended live benchmark")
    records = {row["prompt_key"]: row for row in load_records(prediction_log)}
    if records.keys() != set(keys) or any(
        records[key]["predicted"] != document["lengths"][key]
        or records[key]["raw_prediction"] is None
        or not math.isfinite(records[key]["raw_prediction"])
        for key in keys
    ):
        raise ValueError("The worker did not emit a real prediction and use the assigned score for every prompt")

    outputs = run["output_lens"]
    if outputs != [records[key]["output_tokens"] for key in keys]:
        raise ValueError("Benchmark and scheduler disagree on generated token counts")
    reference_lengths = document["reference_output_lengths"]
    print(json.dumps({
        "shuffle_seed": document["shuffle_seed"],
        "requests_with_verified_assignment": len(keys),
        "predictions_from_other_prompts": sum(k != document["donor_prompt_keys"][k] for k in keys),
        "output_lengths_changed_vs_mlp": sum(a != b for a, b in zip(outputs, reference_lengths, strict=True)),
        "original_mlp_output_tokens": sum(reference_lengths),
        "shuffled_output_tokens": sum(outputs),
        "shuffled_prediction_pearson": pearson([document["lengths"][key] for key in keys], outputs),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    for field in ("dataset", "reference", "prediction_log", "output"):
        make.add_argument(field, type=Path)
    verify = commands.add_parser("audit")
    for field in ("lookup", "result", "prediction_log"):
        verify.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"prepare": prepare, "audit": audit}[command](**args)


if __name__ == "__main__":
    main()
