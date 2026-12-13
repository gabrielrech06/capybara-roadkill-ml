# fit internal holdout models across seeds and summarize their performance.

from __future__ import annotations
import json
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from .config import (
    format_report_path,
    get_dataset_path,
    get_split_path,
    SPLIT_RANDOM_STATE,
    get_tuning_params_path,
    get_model_output_dir,
    get_report_dir,
    get_thresholds_filename,
    resolve_project_path,
    validate_feature_set,
    validate_group,
    validate_metric,
    validate_model,
    validate_task,
)
from .data import load_dataset, split_train_val_test
from .models import extract_best_params, get_model
from .reporting import ensure_dir, save_json, save_metrics_table


@dataclass
class TrainingConfig:
    """store the internal classifier, predictor set, seeds and parameter/output paths."""

    model: str
    task: str
    metric: str
    group: str
    feature_set: str
    seed: int = 7
    n_seeds: int = 30
    data_dir: str | Path = "data"
    models_dir: str | Path = "models"
    reports_dir: str | Path = "reports"
    params_path: str | Path | None = None
    overwrite: bool = False


def normalize_training_config(config: TrainingConfig) -> TrainingConfig:
    """validate supported experiment identifiers and require a positive seed count."""
    config.model = validate_model(config.model)
    config.task = validate_task(config.task)
    config.metric = validate_metric(config.task, config.metric)
    config.group = validate_group(config.group)
    config.feature_set = validate_feature_set(config.feature_set)
    config.n_seeds = int(config.n_seeds)
    if config.n_seeds < 1:
        raise ValueError("n_seeds must be >= 1.")
    return config


def set_random_seed(seed: int):
    """seed the Python and NumPy random generators."""
    random.seed(seed)
    np.random.seed(seed)


def load_params(config: TrainingConfig) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    """read the explicit or default saved hyperparameters and retain their source payload."""
    params_path = (
        resolve_project_path(config.params_path)
        if config.params_path is not None
        else get_tuning_params_path(config.models_dir, config.model)
    )
    if not params_path.exists():
        raise FileNotFoundError(f"Best-params file not found: {params_path}. Run the matching tune script first or pass --params-path.")
    
    payload = json.loads(params_path.read_text(encoding="utf-8"))
    return payload, extract_best_params(payload), params_path


def build_metric_row(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    """prefix metric names with their validation or test partition identifier."""
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def get_fit_seeds(config: TrainingConfig) -> list[int]:
    """return consecutive estimator seeds independently of the fixed holdout seed."""
    return [int(config.seed) + idx for idx in range(int(config.n_seeds))]


def should_summarize_column(key: str, value: Any) -> bool:
    """identify numeric validation/test diagnostics eligible for seed aggregation."""
    if key in {"train_pct", "val_pct", "test_pct"}:
        return False
    if not (key.startswith("val_") or key.startswith("test_") or key == "best_val_f1"):
        return False
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


def format_mean_std(mean: float, std: float) -> str:
    """format a mean and standard deviation using the saved six-decimal convention."""
    return f"{mean:.6f} +/- {std:.6f}"


def summarize_metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """summarize metrics across fitting seeds using means and sample standard deviations."""
    ok_rows = [row for row in rows if row.get("status") == "ok"]

    summary: dict[str, Any] = {
        "period": "full_period",
        "n_requested_seeds": int(len(rows)),
        "n_successful_seeds": int(len(ok_rows)),
    }

    for key in ("n_rows", "n_train", "n_val", "n_test", "train_pct", "val_pct", "test_pct"):
        if ok_rows and key in ok_rows[0]:
            summary[key] = ok_rows[0][key]

    metric_keys = []
    for row in ok_rows:
        for key, value in row.items():
            if should_summarize_column(key, value) and key not in metric_keys:
                metric_keys.append(key)
    
    for key in metric_keys:
        values = np.asarray([float(row[key]) for row in ok_rows if key in row], dtype=float)
        non_nan = values[~np.isnan(values)]

        if non_nan.size == 0:
            summary[key] = format_mean_std(float("nan"), float("nan"))
        else:
            mean = float(np.mean(non_nan))
            std = float(np.std(non_nan, ddof=1)) if non_nan.size > 1 else 0.0
            summary[key] = format_mean_std(mean, std)
    
    return [summary]


def save_seed_artifacts(model_impl, artifacts: dict[str, Any], output_dir: Path, fit_seed: int) -> dict[str, Path]:
    """save each fitted model with its seed and training-count threshold sidecar."""
    suffix = f"seed_{fit_seed}"
    save_json(output_dir / get_thresholds_filename(suffix), artifacts["risk_thresholds"])
    saved_paths = model_impl.save(artifacts, output_dir, suffix=suffix)
    return saved_paths


def train_one(config: TrainingConfig, df, params: dict[str, Any]):
    """fit and retain every seed on the fixed holdout without ranking or selecting runs."""
    split = split_train_val_test(df, config.feature_set, split_path=get_split_path(config.data_dir))

    output_dir = get_model_output_dir(config.models_dir, config.group, config.task, config.feature_set)
    report_dir = get_report_dir(config.reports_dir, config.group, config.task, config.feature_set, config.model, config.metric)
    ensure_dir(output_dir)
    ensure_dir(report_dir)
    
    model_impl = get_model(config.model)
    rows: list[dict[str, Any]] = []

    for fit_seed in get_fit_seeds(config):
        base_row: dict[str, Any] = {
            "status": "ok",
            "model": config.model,
            "feature_set": config.feature_set,
            "period": "full_period",
            "fit_seed": int(fit_seed),
            "split_seed": SPLIT_RANDOM_STATE,
            "n_rows": int(len(df)),
            "n_train": int(len(split.X_train)),
            "n_val": int(len(split.X_val)),
            "n_test": int(len(split.X_test)),
            "train_pct": split.split_info["train"],
            "val_pct": split.split_info["validation"],
            "test_pct": split.split_info["test"],
            "model_path": "",
            "scaler_path": "",
        }
        artifacts = None

        try:
            try:
                artifacts = model_impl.fit_binary(params, split, fit_seed)
            except Exception as exc:
                failed_row = {**base_row, "status": "failed", "reason": str(exc)}
                rows.append(failed_row)
                continue

            row = {**base_row, "balance_strategy": artifacts["balance"].get("strategy")}
            row["decision_threshold"] = artifacts["decision_threshold"]
            row["best_val_f1"] = artifacts["best_val_f1"]
            row.update(build_metric_row("val", artifacts["val_metrics"]))
            row.update(build_metric_row("test", artifacts["test_metrics"]))
            saved_paths = save_seed_artifacts(model_impl, artifacts, output_dir, fit_seed)
            row["model_path"] = format_report_path(saved_paths["model_path"])
            row["scaler_path"] = format_report_path(saved_paths.get("scaler_path"))
            rows.append(row)
        except BaseException as exc:
            rows.append({**base_row, "status": "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed", "reason": f"{type(exc).__name__}: {exc}"})
            raise
        finally:
            artifacts = None
            try:
                if config.model == "mlp":
                    model_impl.release_training_resources()
            finally:
                save_metrics_table(report_dir, rows, filename="metrics_by_seed.csv")

    if not any(row["status"] == "ok" for row in rows):
        raise ValueError(f"All {config.n_seeds} training seed runs failed.")

    failed = [row for row in rows if row["status"] != "ok"]
    if failed:
        raise RuntimeError(f"{len(failed)}/{config.n_seeds} fitting seeds failed; no complete summary was exported. First failure: {failed[0]['reason']}")

    return rows


def build_training_config_payload(config: TrainingConfig, params_payload: dict[str, Any]) -> dict[str, Any]:
    """record model settings, hyperparameters and the fixed internal holdout protocol."""
    return {
        "model": config.model, "task": config.task, "metric": config.metric,
        "group": config.group, "feature_set": config.feature_set,
        "seed": config.seed, "n_seeds": config.n_seeds,
        "params_payload": params_payload,
        "split_seed": SPLIT_RANDOM_STATE, "fit_seeds": get_fit_seeds(config),
        "protocol": "fixed_stratified_holdout",
        "split_path": format_report_path(get_split_path(config.data_dir)),
        "analysis_window": {"start": "2002-06", "end": "2024-05"},
    }


def training_is_complete(config: TrainingConfig) -> bool:
    """recognize only complete results for the requested seeds and parameters."""
    report_dir = get_report_dir(config.reports_dir, config.group, config.task, config.feature_set, config.model, config.metric)
    output_dir = get_model_output_dir(config.models_dir, config.group, config.task, config.feature_set).resolve()

    try:
        params_payload, _, _ = load_params(config)
        saved_config = json.loads((report_dir / "config.json").read_text(encoding="utf-8"))

        if saved_config != build_training_config_payload(config, params_payload):
            return False

        with (report_dir / "metrics_by_seed.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

        if [int(row["fit_seed"]) for row in rows] != get_fit_seeds(config) or any(row["status"] != "ok" for row in rows):
            return False

        for row in rows:
            model_path = resolve_project_path(row["model_path"]).resolve()

            if model_path.parent != output_dir or not model_path.is_file():
                return False
            if not all(np.isfinite(float(row[key])) for key in
                    ("decision_threshold", "test_auc_roc", "test_auc_pr", "test_f1_high_risk", "test_f1_macro")):
                return False
            if config.model == "mlp" and not resolve_project_path(row["scaler_path"]).is_file():
                return False

        with (report_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            summaries = list(csv.DictReader(stream))

        return len(summaries) == 1 and all(int(summaries[0][key]) == config.n_seeds for key in ("n_requested_seeds", "n_successful_seeds"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def train(config: TrainingConfig):
    """load the article data, fit the configured classifier and save its result summary."""
    config = normalize_training_config(config)
    set_random_seed(config.seed)

    params_payload, params, _ = load_params(config)
    data_path = get_dataset_path(config.data_dir, config.feature_set)
    df = load_dataset(data_path)

    report_dir = get_report_dir(config.reports_dir, config.group, config.task, config.feature_set, config.model, config.metric)
    output_dir = get_model_output_dir(config.models_dir, config.group, config.task, config.feature_set)

    if not config.overwrite and ((report_dir.is_dir() and any(report_dir.iterdir())) or
            (output_dir.is_dir() and any(output_dir.glob(f"{config.model}_model_seed_*")))):
        raise FileExistsError("Training outputs already exist. Use a fresh output directory or explicitly pass --overwrite.")
    if config.overwrite:
        (report_dir / "metrics.csv").unlink(missing_ok=True)

    save_json(report_dir / "config.json", build_training_config_payload(config, params_payload))

    rows = train_one(config, df, params)
    metrics_rows = summarize_metric_rows(rows)
    save_metrics_table(report_dir, metrics_rows, filename="metrics.csv")
    
    return rows
