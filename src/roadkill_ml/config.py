# define predictor sets, supported experiments and repository artifact paths.

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


BASE = (
    "P",
    "Pcum_3m",
    "Pcum_6m",
    "T",
    "WaterLevel",
    "WaterLev_disp_3month",
    "WaterLev_disp_6month",
    "Autumn",
    "Spring",
    "Summer",
    "Winter",
    "PET",
    "PETcum_3m",
    "PETcum_6m",
    "TFlow_growingMedium",
    "TFlow_growingLow",
    "TFlow_decreasingHigh",
    "TFlow_decreasingMedium",
    "TFlow_decreasingLow",
    "Month_Sin",
    "Month_Cos",
)
KM = ("Km",)
RS500 = (
    "NDVI_mean_500m", "NDVI_std_500m", "NDMI_mean_500m", "NDMI_std_500m",
    "MNDWI_mean_500m", "MNDWI_std_500m", "LST_mean_500m", "LST_std_500m",
)
RS1000 = (
    "NDVI_mean_1km", "NDVI_std_1km", "NDMI_mean_1km", "NDMI_std_1km",
    "MNDWI_mean_1km", "MNDWI_std_1km", "LST_mean_1km", "LST_std_1km",
)
MAIN_FEATURE_SETS = {
    "BASE": BASE,
    "BASE_KM": (*BASE, *KM),
    "BASE_RS500": (*BASE, *RS500),
    "BASE_RS1000": (*BASE, *RS1000),
    "BASE_KM_RS500": (*BASE, *KM, *RS500),
    "BASE_KM_RS1000": (*BASE, *KM, *RS1000),
}
DATASET_PATH = PROJECT_ROOT / "data/DataCapybaraMain.csv"
SPLIT_PATH = DATASET_PATH.with_name("split_70_15_15_seed7.json")
SPLIT_RANDOM_STATE = 7


@dataclass(frozen=True)
class GroupConfig:
    """store the group identifier and model-directory spelling."""

    key: str
    model_dir: str


GROUPS: dict[str, GroupConfig] = {
    "hydrochoeros": GroupConfig(
        key="hydrochoeros",
        model_dir="Hydrochoeros",
    ),
}

TASK_DIRS = {
    "binary": "BinaryClassification",
}

VALID_MODELS = ("xgb", "rf", "mlp")
VALID_GROUPS = tuple(GROUPS)
VALID_TASKS = tuple(TASK_DIRS)
VALID_FEATURE_SETS = tuple(MAIN_FEATURE_SETS)
BINARY_METRIC = "roc"


def validate_choice(value: str, valid: tuple[str, ...], field_name: str) -> str:
    """normalize a supported option to lowercase or report an invalid value."""
    normalized = value.lower()
    if normalized not in valid:
        raise ValueError(f"Invalid {field_name}: {value!r}. Expected one of {valid}.")
    return normalized


def validate_task(task: str) -> str:
    """validate the binary task identifier used by this branch."""
    return validate_choice(task, VALID_TASKS, "task")


def validate_group(group: str) -> str:
    """validate the capybara group identifier used by this branch."""
    return validate_choice(group, VALID_GROUPS, "group")


def validate_feature_set(feature_set: str) -> str:
    """validate feature-set name and return its uppercase spelling."""
    normalized = feature_set.strip().upper()
    if normalized not in MAIN_FEATURE_SETS:
        raise ValueError(f"Invalid feature_set: {feature_set!r}. Expected one of {VALID_FEATURE_SETS}.")
    return normalized


def validate_model(model: str) -> str:
    """validate the RF, XGBoost or MLP model identifier."""
    return validate_choice(model, VALID_MODELS, "model")


def validate_metric(task: str, metric: str) -> str:
    """validate the ROC tuning objective for the supported task."""
    task = validate_task(task)
    metric = metric.lower()
    if metric != BINARY_METRIC:
        raise ValueError(f"Invalid metric {metric!r} for task {task!r}. Expected {BINARY_METRIC!r}.")
    return metric


def get_group_config(group: str) -> GroupConfig:
    """return the dataset and model-directory settings for a validated group."""
    return GROUPS[validate_group(group)]


def resolve_project_path(path: str | Path) -> Path:
    """resolve a relative path beneath the repository root, preserving absolute paths."""
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def format_report_path(path: str | Path | None) -> str:
    """represent repository paths relatively and preserve external absolute paths."""
    if path is None:
        return ""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def get_feature_columns(feature_set: str, available_columns=None) -> list[str]:
    """select a predictor list without targets or observation identifiers."""
    columns = list(MAIN_FEATURE_SETS[validate_feature_set(feature_set)])
    allowed = set(BASE + KM + RS500 + RS1000)

    if len(columns) != len(set(columns)) or set(columns) - allowed:
        raise ValueError("Predictors contain a duplicate or unapproved attribute.")
    if {"Count", "Year", "Month", "HI"}.intersection(columns):
        raise ValueError("Target or observation identifiers cannot be predictors.")
    if available_columns is not None:
        available = list(available_columns)
        if len(available) != len(set(available)):
            raise ValueError("Dataset contains duplicate column names.")
        missing = set(columns) - set(available)
        if missing:
            raise ValueError(f"Missing predictors: {sorted(missing)}")

    return columns


def get_dataset_path(data_dir: str | Path = "data", feature_set: str = "BASE_KM") -> Path:
    """resolve the same main CSV for every feature set."""
    validate_feature_set(feature_set)
    return resolve_project_path(data_dir) / DATASET_PATH.name


def get_split_path(data_dir: str | Path = "data") -> Path:
    """resolve the single holdout shared by all models and feature sets."""
    return resolve_project_path(data_dir) / SPLIT_PATH.name


def get_task_dir(task: str) -> str:
    """return the model-directory name for the binary task."""
    return TASK_DIRS[validate_task(task)]


def get_model_output_dir(models_dir: str | Path, group: str, task: str, feature_set: str) -> Path:
    """compose a model artifact directory from the group, task and predictor set."""
    group_cfg = get_group_config(group)
    return resolve_project_path(models_dir) / group_cfg.model_dir / get_task_dir(task) / validate_feature_set(feature_set)


def get_tuning_dir(models_dir: str | Path, model: str) -> Path:
    """resolve one tuning directory per algorithm, independent of feature selection."""
    return resolve_project_path(models_dir) / "tuning" / validate_model(model)


def get_tuning_params_path(models_dir: str | Path, model: str) -> Path:
    """resolve the shared hyperparameters used by all 6 feature sets."""
    return get_tuning_dir(models_dir, model) / get_best_params_filename("binary", model, BINARY_METRIC)


def get_best_params_filename(task: str, model: str, metric: str) -> str:
    """build the validated model/objective hyperparameter filename."""
    task = validate_task(task)
    model = validate_model(model)
    metric = validate_metric(task, metric)
    return f"best_params_{model}_{metric}.json"


def get_model_filename(model: str, suffix: str | None = None) -> str:
    """build a model filename with its optional suffix and storage extension."""
    model = validate_model(model)
    stem = f"{model}_model" if suffix is None else f"{model}_model_{suffix}"
    if model == "mlp":
        return f"{stem}.keras"
    return f"{stem}.pkl"


def get_scaler_filename(suffix: str | None = None) -> str:
    """build the MLP scaler filename with an optional run suffix."""
    stem = "mlp_scaler" if suffix is None else f"mlp_scaler_{suffix}"
    return f"{stem}.pkl"


def get_thresholds_filename(suffix: str) -> str:
    """build the count-threshold sidecar filename for a run suffix."""
    return f"thresholds_{suffix}.json"


def get_report_dir(reports_dir: str | Path, group: str, task: str, feature_set: str, model: str, metric: str) -> Path:
    """resolve a holdout evaluation directory for a model and predictor set."""
    validate_group(group)
    validate_task(task)
    validate_metric(task, metric)
    return resolve_project_path(reports_dir) / "holdout_evaluation" / validate_feature_set(feature_set) / validate_model(model)
