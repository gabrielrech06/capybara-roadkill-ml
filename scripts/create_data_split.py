#!/usr/bin/env python3
# persist the shared stratified holdout without creating partition datasets.

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.config import DATASET_PATH, SPLIT_PATH, resolve_project_path
from roadkill_ml.data import create_fixed_split, load_dataset


def main():
    parser = argparse.ArgumentParser(description="Create the fixed stratified 70/15/15 split with seed 7.")
    parser.add_argument("--input-csv", default=DATASET_PATH)
    parser.add_argument("--output", help="Split JSON path. defaults beside the input CSV.")
    args = parser.parse_args()

    input_path = resolve_project_path(args.input_csv)
    output = resolve_project_path(args.output) if args.output else input_path.with_name(SPLIT_PATH.name)
    frame = load_dataset(input_path)
    indices = create_fixed_split(frame, output)
    y = (frame["Count"] > 2).astype(int)

    print(f"Fixed split: {output}")
    for name, positions in indices.items():
        hi = int(y.iloc[positions].sum())
        n = len(positions)
        print(f"{name}: n={n} ({n / len(frame):.4%}); LI={n - hi} ({(n - hi) / n:.4%}); HI={hi} ({hi / n:.4%})")


if __name__ == "__main__":
    main()