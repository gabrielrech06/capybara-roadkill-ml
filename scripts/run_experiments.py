#!/usr/bin/env python3
# run the internal model and predictor-set comparison across fitting seeds.

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadkill_ml.config import PROJECT_ROOT, VALID_FEATURE_SETS, VALID_MODELS, get_tuning_params_path, get_report_dir
from roadkill_ml.training import TrainingConfig, training_is_complete


GROUP = "hydrochoeros"
TASK = "binary"
METRIC = "roc"
DEFAULT_MODELS = ("rf", "xgb", "mlp")

TRAIN_SCRIPTS = {
    "rf": Path("scripts/train_rf.py"),
    "xgb": Path("scripts/train_xgb.py"),
    "mlp": Path("scripts/train_mlp.py"),
}


@dataclass(frozen=True)
class Experiment:
    """store one model/predictor configuration, its paths and its training command."""

    model: str
    feature_set: str
    params_path: Path
    report_dir: Path
    command: list[str]


def parse_args():
    """parse the model/predictor grid, fitting seeds and input/output paths."""

    parser = argparse.ArgumentParser(description="Run roadkill training experiments.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=VALID_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--feature-sets", nargs="+", choices=VALID_FEATURE_SETS, default=list(VALID_FEATURE_SETS))
    parser.add_argument("--n-seeds", "--n_seeds", dest="n_seeds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7, help="Estimator/search seed. the persisted holdout always uses seed 7.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--params-models-dir", default="models", help="Root containing tuning and the shared parameters for each algorithm.")
    parser.add_argument("--model-runs-dir", default="models/experiments")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--overwrite", action="store_true", help="Run even when previous outputs already exist.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop after the first failed experiment.")
    args = parser.parse_args()

    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1.")
    return args


def build_command(args, model: str, feature_set: str, params_path: Path) -> list[str]:
    """build a model-specific training command using the requested seed and paths."""
    model_runs_dir = Path(args.model_runs_dir) / model
    command = [
        sys.executable,
        str(PROJECT_ROOT / TRAIN_SCRIPTS[model]),
        "--feature-set",
        feature_set,
        "--seed",
        str(args.seed),
        "--n-seeds",
        str(args.n_seeds),
        "--data-dir",
        args.data_dir,
        "--models-dir",
        str(model_runs_dir),
        "--reports-dir",
        args.reports_dir,
    ]
    command.extend(["--params-path", str(params_path)])
    if args.overwrite:
        command.append("--overwrite")
    return command


def build_experiment(args, model: str, feature_set: str) -> Experiment:
    """resolve shared parameters and the report path for one grid entry."""
    params_path = get_tuning_params_path(args.params_models_dir, model)
    report_dir = get_report_dir(args.reports_dir, GROUP, TASK, feature_set, model, METRIC)
    command = build_command(args, model, feature_set, params_path)
    return Experiment(
        model=model,
        feature_set=feature_set,
        params_path=params_path,
        report_dir=report_dir,
        command=command,
    )


def iter_experiments(args):
    """yield the requested model and predictor-set combinations."""
    for model in args.models:
        for feature_set in args.feature_sets:
            yield build_experiment(args, model, feature_set)


def print_summary(total: int, success: int, failed: int, skipped: int) -> None:
    """report how many experiments succeeded, failed or reused existing results."""
    print("\nsummary:")
    print(f"  total: {total}")
    print(f"  success: {success}")
    print(f"  failed: {failed}")
    print(f"  skipped: {skipped}")


def main() -> int:
    """run the internal model/predictor grid and report failures or saved results."""
    args = parse_args()
    total = 0
    success = 0
    failed = 0
    skipped = 0

    for experiment in iter_experiments(args):
        total += 1
        label = f"{experiment.model}/{experiment.feature_set}"

        params_missing = not experiment.params_path.exists()
        if params_missing and not args.dry_run:
            failed += 1
            print(f"[FAILED] {label}: params file not found: {experiment.params_path}")
            if args.fail_fast:
                break
            continue

        if experiment.report_dir.is_dir() and any(experiment.report_dir.iterdir()) and not args.overwrite:
            config = TrainingConfig(model=experiment.model, task=TASK, metric=METRIC, group=GROUP,
                feature_set=experiment.feature_set, seed=args.seed, n_seeds=args.n_seeds, data_dir=args.data_dir,
                models_dir=Path(args.model_runs_dir) / experiment.model,
                reports_dir=args.reports_dir, params_path=experiment.params_path)

            if training_is_complete(config):
                skipped += 1
                print(f"[SKIPPED] {label}: complete outputs match the requested seeds and parameters.")
            else:
                failed += 1
                print(f"[FAILED] {label}: existing outputs are incomplete or differ from this run; use a fresh directory or --overwrite.")
                if args.fail_fast:
                    break
            continue

        if args.dry_run:
            missing_note = " [params missing]" if params_missing else ""
            print(f"[COMMAND]{missing_note} {shlex.join(experiment.command)}", flush=True)
            success += 1
            continue

        print(f"[COMMAND] {shlex.join(experiment.command)}", flush=True)
        completed = subprocess.run(experiment.command, cwd=PROJECT_ROOT)
        if completed.returncode == 0:
            success += 1
            continue

        failed += 1
        print(f"[FAILED] {label}: command exited with code {completed.returncode}.")
        if args.fail_fast:
            break

    print_summary(total=total, success=success, failed=failed, skipped=skipped)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
