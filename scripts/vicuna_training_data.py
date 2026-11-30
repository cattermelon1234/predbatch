"""Load label tables and individual feature families from a completed run."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .export_vicuna_lmsys import file_sha256
from .vicuna_shards import FEATURES, FeatureShards


def load_labels(directory):
    """Return one row per example with its shard filename and array row."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if not (directory / "validation.json").is_file():
        raise ValueError("Wait for the completed extraction's validation.json")
    shards = FeatureShards(directory, manifest)
    if shards.completed_rows != manifest["source"]["rows"]:
        raise ValueError("Extraction is incomplete")

    rows = []
    for part in range(shards.part):
        stem = f"part-{part:06d}"
        marker = json.loads((directory / f"{stem}.json").read_text())
        table = directory / f"{stem}.jsonl"
        if file_sha256(table) != marker["files"][table.name]["sha256"]:
            raise ValueError(f"Label checksum mismatch in {table.name}")
        with table.open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                ref = row.pop("feature_ref")
                if ref != {"file": f"{stem}.npz", "row": index}:
                    raise ValueError(f"Feature reference mismatch in {table.name}, row {index}")
                rows.append({**row, "shard": ref["file"], "feature_row": ref["row"]})

    labels = pd.DataFrame(rows)
    if len(labels) != shards.completed_rows or labels.duplicated(["conversation_id", "message_index"]).any():
        raise ValueError("Label rows are missing or duplicated")
    return labels


def load_pooled_vectors(directory, labels, feature="last_token"):
    """Read one pooled feature matrix as float32, in label table order."""
    if feature not in FEATURES[:-1]:
        raise ValueError(f"Choose one of the pooled vectors: {FEATURES[:-1]}")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    width = manifest["source"]["hidden_size"]
    vectors = np.empty((len(labels), width), dtype=np.float32)
    for shard, rows in labels.reset_index(drop=True).groupby("shard", sort=False):
        positions = rows["feature_row"].to_numpy()
        with np.load(directory / shard, allow_pickle=False) as archive:
            expected = rows["conversation_id"] + ":" + rows["message_index"].astype(str)
            if not np.array_equal(archive["example_ids"][positions], expected.to_numpy()):
                raise ValueError(f"Label and vector IDs differ in {shard}")
            values = archive[feature][positions]
            if values.shape != (len(rows), width) or values.dtype != np.float16 or not np.isfinite(values).all():
                raise ValueError(f"Invalid {feature} in {shard}")
            vectors[rows.index] = values
    return vectors
