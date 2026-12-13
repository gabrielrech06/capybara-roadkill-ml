#!/usr/bin/env python3
# search MLP hyperparameters across the complete 500 m and 1 km feature sets.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadkill_ml.tuning import TuningConfig, run_tuning

MODEL = "mlp"


def parse_args():
    """parse search settings and the completed-trial target."""
    parser = argparse.ArgumentParser(description="Tune TensorFlow MLP model with Optuna.")
    parser.add_argument("--seed", type=int, default=7, help="Estimator/search seed. the persisted holdout always uses seed 7.")
    parser.add_argument("--n-trials", type=int, default=100, help="Target number of completed trials, including saved trials.")
    parser.add_argument("--cv-folds", type=int, choices=(5,), default=5)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--isolate-trials", action="store_true", help="Run each trial's 10 fits in a fresh process, bounding TensorFlow runtime memory retention.")
    args = parser.parse_args()
    return args


def main():
    """resume the MLP study on the two complete feature sets."""
    args = parse_args()
    result = run_tuning(
        TuningConfig(
            model=MODEL,
            task="binary",
            metric="roc",
            group="hydrochoeros",
            seed=args.seed,
            n_trials=args.n_trials,
            cv_folds=args.cv_folds,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            isolate_mlp_trials=args.isolate_trials,
        )
    )
    print(f"Tuning finished. Best params saved to {result.params_path}")


if __name__ == "__main__":
    main()
