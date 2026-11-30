"""Write and verify bounded feature shards on the mounted filesystem."""

import json
from pathlib import Path
import os

import numpy as np

from .export_vicuna_lmsys import atomic_text, file_sha256, write_json


FEATURES = ("last_token", "mean_pool", "last8_pool", "last32_pool", "last64_hidden_states")


def prefix_features(hidden, prefix_length):
    hidden = np.asarray(hidden)
    if hidden.ndim != 2 or not 0 < prefix_length <= len(hidden):
        raise ValueError("Invalid prefix boundary or hidden-state shape")
    prefix = hidden[:prefix_length]
    if not np.isfinite(prefix).all():
        raise ValueError("Nonfinite hidden states")
    native = prefix.astype(np.float16)
    if not np.array_equal(native.astype(prefix.dtype), prefix):
        raise ValueError("Returned states are not losslessly representable in native FP16")
    tail = np.zeros((64, prefix.shape[1]), dtype=np.float16)
    tail[-min(64, prefix_length):] = native[-64:]
    return {
        "last_token": native[-1].copy(),
        "mean_pool": native.mean(axis=0, dtype=np.float32).astype(np.float16),
        "last8_pool": native[-8:].mean(axis=0, dtype=np.float32).astype(np.float16),
        "last32_pool": native[-32:].mean(axis=0, dtype=np.float32).astype(np.float16),
        "last64_hidden_states": tail,
    }


class FeatureShards:
    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("Resume configuration differs; use a new output directory")
        else:
            if any(self.directory.iterdir()):
                raise ValueError("Output has files but no manifest")
            write_json(path, manifest)
        self.next_job = 0
        self.part = 0
        self.completed_rows = 0
        for marker in sorted(self.directory.glob("part-*.json")):
            commit = json.loads(marker.read_text())
            if marker.name != f"part-{self.part:06d}.json" or commit["start_job"] != self.next_job:
                raise ValueError("Noncontiguous shard commits")
            if (commit["next_job"] <= self.next_job or commit["rows"] < 1
                    or set(commit["files"]) != {marker.stem + ".npz", marker.stem + ".jsonl"}):
                raise ValueError("Invalid shard commit")
            for name, info in commit["files"].items():
                if Path(name).name != name or (self.directory / name).stat().st_size != info["bytes"]:
                    raise ValueError("Missing or incomplete committed shard")
            # Full array checksums are recorded for verification when consuming
            # shards; resume avoids rereading hundreds of GiB from network storage.
            self.next_job = commit["next_job"]
            self.completed_rows += commit["rows"]
            self.part += 1

    def commit(self, rows, features, next_job):
        if not rows or next_job <= self.next_job:
            raise ValueError("Empty shard or nonadvancing cursor")
        stem = f"part-{self.part:06d}"
        ids = [f"{row['conversation_id']}:{row['message_index']}" for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate example key within shard")
        arrays = {name: np.stack([feature[name] for feature in features]) for name in FEATURES}
        if len(features) != len(rows) or any(a.dtype != np.float16 or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Feature rows are misaligned or invalid")
        feature_file = stem + ".npz"
        table = [{**row, "feature_ref": {"file": feature_file, "row": i}} for i, row in enumerate(rows)]
        feature_path = self.directory / feature_file
        pending = feature_path.with_suffix(".npz.tmp")
        with pending.open("wb") as stream:
            np.savez(stream, example_ids=np.array(ids), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(feature_path)
        table_path = self.directory / (stem + ".jsonl")
        with atomic_text(table_path) as stream:
            for row in table:
                stream.write(json.dumps(row) + "\n")
        files = {path.name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
                 for path in (feature_path, table_path)}
        write_json(self.directory / (stem + ".json"), {
            "start_job": self.next_job, "next_job": next_job,
            "rows": len(rows), "files": files,
        })
        self.next_job = next_job
        self.completed_rows += len(rows)
        self.part += 1
        print(f"Committed {self.completed_rows} rows / {self.next_job} conversations to {self.directory}", flush=True)


def read_shard(directory, part):
    """Load and verify one committed shard for training or notebook review."""
    directory = Path(directory)
    stem = f"part-{part:06d}"
    commit = json.loads((directory / (stem + ".json")).read_text())
    for name, info in commit["files"].items():
        if Path(name).name != name or file_sha256(directory / name) != info["sha256"]:
            raise ValueError("Shard checksum mismatch")
    rows = [json.loads(line) for line in (directory / (stem + ".jsonl")).read_text().splitlines()]
    with np.load(directory / (stem + ".npz"), allow_pickle=False) as archive:
        features = {name: archive[name] for name in FEATURES}
        if archive["example_ids"].tolist() != [f"{r['conversation_id']}:{r['message_index']}" for r in rows]:
            raise ValueError("Example/feature alignment mismatch")
    return rows, features
