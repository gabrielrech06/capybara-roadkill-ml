#!/usr/bin/env python3
# fit the definitive spatial RF panel, or summarize cached predictions without fitting.

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.final_crossfit import DEFAULT_OUTPUT, FEATURE_SETS, run_final_crossfit, summarize_final_crossfit
from roadkill_ml.mapping_config import DEFAULT_BACKGROUND_PATH


def main():
    parser = argparse.ArgumentParser(description="Definitive RF spatial prioritization: grouped 5x5 cross-fitting, no tuning or 2023 holdout.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--params-path", default="models/tuning/rf/best_params_rf_roc.json")
    parser.add_argument("--georeferenced-path", default=None)
    parser.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, default=list(FEATURE_SETS))
    parser.add_argument("--sparse-min-records", type=int, default=10)
    parser.add_argument("--summarize", action="store_true", help="Only validate cached runs and export comparative tables/figures; never fit.")
    parser.add_argument("--figure-feature-sets", nargs="+", choices=FEATURE_SETS, default=["BASE_KM_RS500"])
    parser.add_argument("--skip-figures", action="store_true", help="With --summarize, export tables only.")
    parser.add_argument("--satellite-path", default=DEFAULT_BACKGROUND_PATH, help="Existing background only; no automatic Earth Engine download.")
    parser.add_argument("--satellite-extent", type=float, nargs=4, metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--overwrite-comparisons", action="store_true", help="Replace comparison tables/figures only; never replace completed cross-fit predictions.")
    args = parser.parse_args()
    if args.sparse_min_records < 1 or args.dpi < 1:
        parser.error("Support minimum and dpi must be positive")
    if not args.summarize and (args.skip_figures or args.overwrite_comparisons):
        parser.error("--skip-figures and --overwrite-comparisons require --summarize")
    if args.summarize:
        result = summarize_final_crossfit(args.output_dir, tuple(args.figure_feature_sets), args.skip_figures,
            args.satellite_path, args.satellite_extent, args.dpi, args.overwrite_comparisons)
    else:
        result = run_final_crossfit(args.output_dir, args.data_dir, args.params_path, args.georeferenced_path,
            tuple(args.feature_sets), args.sparse_min_records)
    print(result)


if __name__ == "__main__":
    main()
