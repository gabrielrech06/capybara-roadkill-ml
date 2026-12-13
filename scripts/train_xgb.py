#!/usr/bin/env python3
# fit the internal XGBoost comparison using saved hyperparameters.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadkill_ml.config import VALID_FEATURE_SETS
from roadkill_ml.training import TrainingConfig, train

MODEL = "xgb"


def parse_args():
    """parse the internal XGBoost fitting protocol, parameter source and output paths."""
    parser = argparse.ArgumentParser(description="Train XGBoost roadkill model.")
    parser.add_argument("--feature-set", choices=VALID_FEATURE_SETS, default="BASE_KM")
    parser.add_argument("--seed", type=int, default=7, help="Estimator/search seed. the persisted holdout always uses seed 7.")
    parser.add_argument("--n-seeds", type=int, default=30, help="Number of fixed-split training seeds to run.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--params-path", default=None, help="Optional best-params JSON path.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly allow replacing existing training outputs.")
    args = parser.parse_args()
    return args


def main():
    """fit the internal XGBoost classifier with the requested predictors and paths."""
    args = parse_args()
    rows = train(
        TrainingConfig(
            model=MODEL,
            task="binary",
            metric="roc",
            group="hydrochoeros",
            feature_set=args.feature_set,
            seed=args.seed,
            n_seeds=args.n_seeds,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            params_path=args.params_path,
            overwrite=args.overwrite,
        )
    )
    ok = sum(1 for row in rows if row.get("status") == "ok")
    print(f"Training finished: {ok}/{len(rows)} runs completed.")


if __name__ == "__main__":
    main()
