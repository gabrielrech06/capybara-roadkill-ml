# load RF parameters and prepare aligned full-period model and geographic records.

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from .config import get_feature_columns
from .data import filter_analysis_period, load_dataset
from .mapping_config import EXPECTED_RISK_THRESHOLD
from .models.common import extract_best_params


DEFAULT_GEOREFERENCED_FILENAME = "DataGeoreferencedGroupHydrochoerosRoadkill_Taim.csv"
EXPECTED_ARTICLE_ROWS = 1215
EXPECTED_ARTICLE_GROUPS = 191
EXPECTED_ARTICLE_KMS = 20
EXPECTED_HIGH_RISK_ROWS = 240
RF_PARAM_KEYS = {
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "max_features",
    "class_weight",
    "criterion",
    "bootstrap",
    "max_samples",
}


def resolve_rf_params(params_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """extract and validate the definitive RF tuning parameters."""
    from sklearn.ensemble import RandomForestClassifier

    payload = json.loads(params_path.read_text(encoding="utf-8"))
    extracted = extract_best_params(payload)
    params = {key: extracted[key] for key in RF_PARAM_KEYS if key in extracted}
    required = {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "class_weight"}
    missing = sorted(required - set(params))

    if missing:
        raise ValueError(f"Random Forest parameters are missing required keys: {missing}")
    if (payload.get("best_trial") != 52 or payload.get("n_completed_trials") != 100
            or payload.get("tuning_partition") != "global_training_only"
            or payload.get("intensity_cutoff") != 2 or payload.get("split_seed") != 7
            or payload.get("objective_metric") != "mean_fold_auc_roc_rs500_rs1000"):
        raise ValueError("Expected the definitive RF trial 52, selected on global training only")
    unknown = set(extracted) - RF_PARAM_KEYS
    if unknown:
        raise ValueError(f"Unsupported RF estimator parameters: {sorted(unknown)}")
    RandomForestClassifier(**params)._validate_params()

    return payload, params


def validate_and_merge_records(model_df, georeferenced_df, feature_columns: Sequence[str], risk_threshold: float | None = EXPECTED_RISK_THRESHOLD):
    """join model and georeferenced records after checking keys, counts and predictors."""
    keys = ["Year", "Month", "Km"]
    model_required = set(keys) | {"Count"} | set(feature_columns)
    has_coordinates = georeferenced_df is not None
    if not has_coordinates:
        # Explicitly unavailable coordinates; never infer them from old results.
        georeferenced_df = model_df[keys + ["Count"]].assign(Latitude=np.nan, Longitude=np.nan)
    geo_required = set(keys) | {"Count", "Latitude", "Longitude"}
    missing_model = sorted(model_required - set(model_df.columns))
    missing_geo = sorted(geo_required - set(georeferenced_df.columns))

    if missing_model:
        raise ValueError(f"Model dataset is missing required columns: {missing_model}")
    if missing_geo:
        raise ValueError(f"Georeferenced dataset is missing required columns: {missing_geo}")

    model = model_df.copy()
    geo = georeferenced_df.copy()

    for frame, label in ((model, "model"), (geo, "georeferenced")):
        for column in keys:
            numeric = pd.to_numeric(frame[column], errors="raise")
            if not np.allclose(numeric, np.round(numeric)):
                raise ValueError(f"{label} column {column} must contain integers.")
            frame[column] = numeric.astype(int)

        if frame.duplicated(keys).any():
            duplicate_keys = frame.loc[frame.duplicated(keys, keep=False), keys].drop_duplicates().head(5).to_dict("records")
            raise ValueError(f"{label} dataset has duplicate Year-Month-Km keys: {duplicate_keys}")

    model["Count"] = pd.to_numeric(model["Count"], errors="raise").astype(float)
    geo["Count"] = pd.to_numeric(geo["Count"], errors="raise").astype(float)
    geo["Latitude"] = pd.to_numeric(geo["Latitude"], errors="coerce")
    geo["Longitude"] = pd.to_numeric(geo["Longitude"], errors="coerce")
    if has_coordinates and not np.isfinite(geo[["Latitude", "Longitude"]].to_numpy(dtype=float)).all():
        raise ValueError("Georeferenced dataset contains missing or non-finite coordinates.")

    geo_subset = geo[keys + ["Count", "Latitude", "Longitude"]].rename(columns={"Count": "Count_georeferenced"})
    if len(model) != len(geo) or set(map(tuple, model[keys].to_numpy())) != set(map(tuple, geo[keys].to_numpy())):
        raise ValueError("Model and coordinate tables must contain identical observation keys.")
    merged = model.merge(geo_subset, on=keys, how="left", sort=False, validate="one_to_one", indicator=True)
    unmatched = merged.loc[merged["_merge"] != "both", keys + ["_merge"]]
    if not unmatched.empty:
        raise ValueError(f"Model and georeferenced full period rows do not match one-to-one: {unmatched.head(10).to_dict('records')}")
    if not np.allclose(merged["Count"], merged["Count_georeferenced"]):
        mismatch = merged.loc[~np.isclose(merged["Count"], merged["Count_georeferenced"]), keys + ["Count", "Count_georeferenced"]]
        raise ValueError(f"Count differs between model and georeferenced data: {mismatch.head(10).to_dict('records')}")
    merged = merged.drop(columns=["Count_georeferenced", "_merge"])

    for feature in feature_columns:
        merged[feature] = pd.to_numeric(merged[feature], errors="coerce")
    
    feature_values = merged[list(feature_columns)].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        invalid = {
            feature: int((~np.isfinite(merged[feature].to_numpy(dtype=float))).sum())
            for feature in feature_columns
            if not np.isfinite(merged[feature].to_numpy(dtype=float)).all()
        }
        raise ValueError(f"Model features contain missing or non-finite values: {invalid}")

    coordinate_counts = merged.groupby("Km")[["Latitude", "Longitude"]].nunique(dropna=False)
    if (coordinate_counts > 1).to_numpy().any():
        bad_kms = coordinate_counts.loc[(coordinate_counts > 1).any(axis=1)].index.tolist()
        raise ValueError(f"Each Km must have one coordinate pair; inconsistent Kms: {bad_kms}")

    merged = merged.reset_index(drop=True)
    merged.insert(0, "record_id", np.arange(len(merged), dtype=int))
    merged["group_id"] = merged["Year"].astype(str) + "-" + merged["Month"].astype(str).str.zfill(2)
    if risk_threshold is not None:
        merged["high_risk"] = (merged["Count"] > float(risk_threshold)).astype(int)
    
    return merged


def prepare_article_mapping_data(dataset_path: Path, georeferenced_path: Path, risk_threshold: float, reference_checks: bool = True, feature_set: str = "BASE_KM_RS1000", allow_missing_coordinates: bool = False):
    """prepare full-period mapping records and optionally verify their reference counts."""
    model_df = load_dataset(dataset_path)
    georeferenced_df = None
    if not allow_missing_coordinates or georeferenced_path.is_file():
        georeferenced_df = filter_analysis_period(pd.read_csv(georeferenced_path, usecols=["Year", "Month", "Km", "Count", "Latitude", "Longitude"], float_precision="round_trip"))
    feature_columns = get_feature_columns(feature_set)
    merged = validate_and_merge_records(model_df, georeferenced_df, feature_columns, risk_threshold=risk_threshold)
    q75 = float(merged["Count"].quantile(0.75))

    if not math.isclose(q75, float(risk_threshold), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"full period Count 75th percentile is {q75}, but the fixed risk threshold is {risk_threshold}.")
    if reference_checks:
        expected = {
            "rows": (len(merged), EXPECTED_ARTICLE_ROWS),
            "year-month groups": (merged["group_id"].nunique(), EXPECTED_ARTICLE_GROUPS),
            "Kms": (merged["Km"].nunique(), EXPECTED_ARTICLE_KMS),
            "high-risk rows": (int(merged["high_risk"].sum()), EXPECTED_HIGH_RISK_ROWS),
        }
        mismatches = {name: values for name, values in expected.items() if values[0] != values[1]}
        
        if mismatches:
            details = ", ".join(f"{name}={actual} (expected {wanted})" for name, (actual, wanted) in mismatches.items())
            raise ValueError(f"full period reference checks failed: {details}")
        
        min_period = int((merged["Year"] * 100 + merged["Month"]).min())
        max_period = int((merged["Year"] * 100 + merged["Month"]).max())
        if (min_period, max_period) != (200206, 202405):
            raise ValueError(f"Unexpected full period date range: {min_period}..{max_period}; expected 200206..202405.")
        
    return merged, feature_columns, q75
