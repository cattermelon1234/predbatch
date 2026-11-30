"""Preview one committed activation shard as a pandas DataFrame."""

import argparse
from pathlib import Path

import pandas as pd

from .vicuna_shards import FEATURES, read_shard


def load_preview(directory, part=0, limit=5):
    """Join label rows with NumPy arrays from one verified shard."""
    if part < 0 or limit < 1:
        raise ValueError("part must be nonnegative and limit must be positive")
    rows, features = read_shard(directory, part)
    frame = pd.DataFrame(rows[:limit])
    for name in FEATURES:
        frame[name] = [values.copy() for values in features[name][:len(frame)]]
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing committed feature shards")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    if args.part < 0 or args.rows < 1:
        parser.error("--part must be nonnegative and --rows must be positive")
    frame = load_preview(args.directory, args.part, args.rows)
    # Display array metadata; the returned DataFrame contains the original values.
    formatters = {name: lambda values: f"{values.shape} {values.dtype}" for name in FEATURES}
    print(frame.to_string(index=False, formatters=formatters))


if __name__ == "__main__":
    main()
