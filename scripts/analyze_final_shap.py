#!/usr/bin/env python3
# explain saved final models or combine cached tree/Expected Gradients results.

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.final_shap import DEFAULT_OUTPUT, DEFAULT_REPORTS, FEATURE_SETS, combine_final_shap, run_final_shap


def main():
    parser = argparse.ArgumentParser(description="SHAP HI probabilities from saved models, or cached three-model figures; no refitting.")
    parser.add_argument("--n-seeds", type=int, choices=(1, 30), default=30, help="1: fixed-seed-7 pilot; 30: all seeds 7–36.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--reports-dir", default=DEFAULT_REPORTS)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--workers", type=int, default=1, help="Tree processes; MLP requires 1 and spawns a fresh GPU process per seed.")
    parser.add_argument("--models", nargs="+", choices=("rf", "xgb", "mlp"), default=["rf", "xgb"], help="Use 'mlp' alone for new GradientExplainer runs; trees retain their original workflow.")
    parser.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, default=list(FEATURE_SETS))
    parser.add_argument("--nsamples", type=int, default=1000)
    parser.add_argument("--rseed", type=int, default=7)
    parser.add_argument("--gradient-batch-size", type=int, default=64)
    parser.add_argument("--check-determinism", action="store_true", help="Repeat each gradient explanation with the same rseed; intended for the pilot.")
    parser.add_argument("--max-reconstruction-p95", type=float, default=None, help="Optional user-chosen quality criterion in probability units; no default tolerance.")
    parser.add_argument("--resume", action="store_true", help="MLP only: reuse intact completed seeds with exactly matching settings/assets.")
    parser.add_argument("--combine", action="store_true", help="Read all 450 cached explanations and export new tables/figures; no model loading or SHAP computation.")
    parser.add_argument("--figures-only", action="store_true", help="Export the 21-figure collection from cached results only, to a new directory.")
    parser.add_argument("--tree-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--mlp-dir", default=f"{DEFAULT_REPORTS}/mlp_shap")
    args = parser.parse_args()
    if args.figures_only:
        if args.combine or args.resume:
            parser.error("--figures-only cannot be combined with --combine or --resume")
        from roadkill_ml.shap_figures import DEFAULT_FIGURES, render_shap_collection
        output = args.output_dir if args.output_dir != DEFAULT_OUTPUT else DEFAULT_FIGURES
        files = render_shap_collection(args.tree_dir, args.mlp_dir, output, args.dpi)
        print(f"Saved {len(files)} PNG/PDF files in {output}")
    elif args.combine:
        if args.resume or args.n_seeds != 30 or args.feature_sets != list(FEATURE_SETS):
            parser.error("Comparative export requires the full cached panel; --resume applies only to MLP computation.")
        output = args.output_dir if args.output_dir != DEFAULT_OUTPUT else f"{DEFAULT_REPORTS}/shap_comparison"
        print(combine_final_shap(args.tree_dir, args.mlp_dir, output, args.dpi))
    elif args.models == ["mlp"]:
        from roadkill_ml.mlp_shap import DEFAULT_MLP_OUTPUT, GradientSettings, run_mlp_shap
        settings = GradientSettings(args.nsamples, args.rseed, args.gradient_batch_size, args.check_determinism, args.max_reconstruction_p95)
        output = args.output_dir if args.output_dir != DEFAULT_OUTPUT else DEFAULT_MLP_OUTPUT
        print(run_mlp_shap(output, args.reports_dir, args.data_dir, args.tree_dir, args.n_seeds, tuple(args.feature_sets), settings, args.resume, args.workers))
    else:
        if args.models != ["rf", "xgb"] or args.feature_sets != list(FEATURE_SETS) or args.resume:
            parser.error("Use the original RF/XGBoost grid, --models mlp, or --combine; tree and MLP workers are separate.")
        print(run_final_shap(args.output_dir, args.reports_dir, args.data_dir, args.n_seeds, args.dpi, args.workers))


if __name__ == "__main__":
    main()
