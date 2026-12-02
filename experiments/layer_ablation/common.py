"""Artifact contracts and shared helpers for the layer ablation."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.export_vicuna_lmsys import file_sha256, write_json
from scripts.prediction_report import average_ranks, pearson

PREPARED_SCHEMA = "predbatch.layer-ablation.prepared.v1"
FEATURE_SCHEMA = "predbatch.layer-ablation.features.v1"
SPLITS = ("train", "validation", "test")
DEFAULT_LAYERS = (0, 10, 20, 30, 40)
ROW_FIELDS = (
    "conversation_id",
    "message_index",
    "split",
    "source_split",
    "prompt_token_count",
    "response_token_count",
)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jobs(directory):
    with (Path(directory) / "inputs.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_rows(directory):
    with (Path(directory) / "rows.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ("message_index", "prompt_token_count", "response_token_count"):
            row[name] = int(row[name])
    return rows


def write_rows(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rank_key(identifier, seed):
    return hashlib.sha256(f"{seed}:{identifier}".encode()).hexdigest()


def verify_prepared(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema") != PREPARED_SCHEMA:
        raise ValueError("Expected a prepared layer-ablation subset")
    for name, digest in manifest["files"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Prepared artifact changed: {name}")
    return manifest


def load_features(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema") != FEATURE_SCHEMA or not (directory / "complete.json").is_file():
        raise ValueError("Feature extraction must complete before training")
    if file_sha256(directory / "rows.csv") != manifest["rows_sha256"]:
        raise ValueError("Feature labels changed")
    rows = read_rows(directory)
    if len(rows) != manifest["rows"]:
        raise ValueError("Feature row count differs from labels")
    owners, seen = {}, set()
    for row in rows:
        key = (row["conversation_id"], row["message_index"])
        if key in seen or row["split"] not in SPLITS:
            raise ValueError("Duplicate example or invalid experiment split")
        seen.add(key)
        if owners.setdefault(row["conversation_id"], row["split"]) != row["split"]:
            raise ValueError("A conversation crosses experiment splits")
    return manifest, rows


def feature_matrix(directory, manifest, layer):
    info = manifest["layers"][str(layer)]
    matrix = np.load(Path(directory) / info["file"], mmap_mode="r", allow_pickle=False)
    if matrix.shape != (manifest["rows"], manifest["hidden_size"]) or matrix.dtype != np.float16:
        raise ValueError(f"Invalid feature array for layer {layer}")
    if file_sha256(Path(directory) / info["file"]) != info["sha256"]:
        raise ValueError(f"Feature checksum differs for layer {layer}")
    return matrix


def metrics(actual, prediction):
    actual = np.asarray(actual, dtype=np.float64)
    prediction = np.maximum(np.asarray(prediction, dtype=np.float64), 0)
    if not len(actual) or not np.isfinite(prediction).all():
        raise ValueError("Expected nonempty, finite predictions")
    error = prediction - actual
    variance = np.var(actual)
    return {
        "mae": float(np.abs(error).mean()),
        "mse": float(np.square(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": float(1 - np.square(error).mean() / variance) if variance else None,
        "pearson": pearson(prediction.tolist(), actual.tolist()),
        "spearman": pearson(average_ranks(prediction.tolist()), average_ranks(actual.tolist())),
    }


def write_table(path, rows):
    if not rows:
        raise ValueError("No results to write")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


__all__ = ["file_sha256", "write_json"]
