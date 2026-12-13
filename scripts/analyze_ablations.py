#!/usr/bin/env python3
# analyze seed-paired feature-set contrasts from holdout test set.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadkill_ml.ablation_analysis import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, run_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR, help="Root containing feature-set/model metrics_by_seed.csv files.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="New or empty analysis directory.")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    print(f"Paired contrast analysis saved to: {run_analysis(args.input_dir, args.output_dir, args.dpi)}")


if __name__ == "__main__":
    main()
