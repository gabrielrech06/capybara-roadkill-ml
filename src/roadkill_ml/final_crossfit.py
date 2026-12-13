# run the definitive RF spatial analysis using the existing full-period cross-fit.

from __future__ import annotations
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from .artifact_paths import create_empty_output_dir
from .config import get_dataset_path, get_feature_columns, get_split_path, get_tuning_params_path, resolve_project_path
from .mapping_config import RfRiskMapConfig, DEFAULT_BACKGROUND_PATH
from .mapping_data import DEFAULT_GEOREFERENCED_FILENAME, prepare_article_mapping_data, resolve_rf_params
from .reporting import save_dataframe, save_json
from .risk_scoring import (
    repeated_group_splits, run_repeated_group_crossfit, aggregate_km_risk, build_km_rankings,
    build_priority_segments, build_crossfit_metrics, build_km_agreement_metrics, compare_km_rankings,
)
from .validation import require


FEATURE_SETS = ("BASE_KM", "BASE_RS500", "BASE_RS1000", "BASE_KM_RS500", "BASE_KM_RS1000")
DEFAULT_OUTPUT = "models/experiments/final/reports/rf_crossfit"
INTERPRETATION = (
    "Descriptive spatial prioritization among recorded positive-collision Km-months; not absolute collision risk. "
    "Hyperparameters were selected using part of these observations: OOF exclusion applies to each model fit, "
    "not to the entire hyperparameter-selection process. This is not independent external validation. "
    "The main 70/15/15 evaluation is unchanged; 2023 remains included. Class-weighted RF scores need not be calibrated. "
    "Repeated-score SD and Top-5 frequencies describe split/fit sensitivity, not generalization confidence intervals. "
    "Km support and the distribution of observed months differ; no zero-collision Km-months are added."
)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fold_assignments(records, splits):
    """persist the same per-record fold identities for every configuration."""
    result = records[["record_id", "Year", "Month", "Km", "Count", "group_id", "high_risk"]].copy()
    for repeat, folds in enumerate(splits, 1):
        assignment = np.full(len(records), -1, dtype=int)
        for fold, (train, held) in enumerate(folds, 1):
            require(np.array_equal(np.sort(np.concatenate((train, held))), np.arange(len(records))), "Invalid fold coverage")
            require(not set(records.iloc[train].group_id) & set(records.iloc[held].group_id), "Shared Year-Month groups")
            require((assignment[held] == -1).all(), "Duplicate OOF assignment")
            assignment[held] = fold
        require((assignment > 0).all(), "Incomplete OOF assignment")
        result[f"repeat_{repeat}_fold"] = assignment
    return result


def _verify_sources(request):
    require(all(file_sha256(path) == digest for path, digest in request["source_sha256"].items()),
        "Cross-fit inputs changed; use a new output directory")


def completed_configuration(directory, config_hash):
    """reuse complete intact runs; an interrupted configuration restarts its 25 fits."""
    if not directory.exists() or not any(directory.iterdir()):
        return False
    marker = directory / "manifest.json"
    require(marker.is_file(), f"Unrecognized existing output: {directory}")
    saved = json.loads(marker.read_text())
    require(saved["run_config_sha256"] == config_hash, f"Incompatible configuration: {directory}")
    if saved["status"] == "partial":
        return False
    require(saved["status"] == "complete" and saved["files"], f"Invalid completion marker: {directory}")
    for name, digest in saved["files"].items():
        path = directory / name
        require(path.is_file() and file_sha256(path) == digest, f"Missing or changed completed artifact: {path}")
    return True


def run_final_crossfit(output_dir=DEFAULT_OUTPUT, data_dir="data", params_path=None, georeferenced_path=None,
        feature_sets=FEATURE_SETS, sparse_min_records=10):
    """fit only new/incomplete configurations; never load final holdout models or tune."""
    require(feature_sets and len(set(feature_sets)) == len(feature_sets) and set(feature_sets) <= set(FEATURE_SETS),
        "Select unique feature sets from the five planned spatial configurations")
    require(sparse_min_records >= 1, "Support minimum must be positive")
    output = resolve_project_path(output_dir).resolve()
    dataset = get_dataset_path(data_dir).resolve()
    geo = resolve_project_path(georeferenced_path).resolve() if georeferenced_path else resolve_project_path(data_dir) / DEFAULT_GEOREFERENCED_FILENAME
    params_file = resolve_project_path(params_path).resolve() if params_path else get_tuning_params_path("models", "rf")
    payload, params = resolve_rf_params(params_file)
    sources = {str(path): file_sha256(path) for path in (dataset, params_file)}
    if geo.is_file():
        sources[str(geo)] = file_sha256(geo)
    # Record the main split's integrity; do not use or regenerate its partitions.
    split_path = get_split_path(data_dir)
    if split_path.is_file():
        sources[str(split_path)] = file_sha256(split_path)
    records, _, _ = prepare_article_mapping_data(dataset, geo, 2., feature_set=feature_sets[0], allow_missing_coordinates=True)
    require(records.Count.gt(0).all(), "Only recorded positive-collision observations are supported")
    coordinates_available = np.isfinite(records[["Latitude", "Longitude"]].to_numpy()).all()
    if not coordinates_available:
        warnings.warn("Georeferenced CSV absent: rankings/tables remain available; maps require validated coordinates.", RuntimeWarning)
    for feature in feature_sets:
        get_feature_columns(feature, records.columns)
    splits = repeated_group_splits(records, n_splits=5, n_repeats=5, split_seed=7)
    assignments = fold_assignments(records, splits)
    assignment_bytes = assignments.to_csv(index=False).encode()
    request = {"schema": 1, "source_sha256": sources, "dataset": str(dataset), "georeferenced_path": str(geo),
        "coordinates_available": bool(coordinates_available), "rf_params_path": str(params_file), "rf_params": params,
        "best_trial": payload["best_trial"], "best_value": payload["best_value"], "feature_sets": list(feature_sets),
        "tuning_partition": payload["tuning_partition"], "objective_metric": payload["objective_metric"],
        "feature_columns": {feature: get_feature_columns(feature) for feature in feature_sets}, "n_records": len(records),
        "n_year_month_groups": records.group_id.nunique(), "n_km": records.Km.nunique(), "target": "Count > 2",
        "n_splits": 5, "n_repeats": 5, "split_seeds": list(range(7, 12)), "model_seeds": list(range(7, 32)),
        "grouping": "Year-Month", "permute_group_codes": False, "sparse_min_records": int(sparse_min_records),
        "fold_assignments_sha256": hashlib.sha256(assignment_bytes).hexdigest(),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn")},
        "interpretation": INTERPRETATION}
    # Normalize NumPy counters before exact comparison with the saved JSON.
    request["n_year_month_groups"], request["n_km"] = int(request["n_year_month_groups"]), int(request["n_km"])
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        require(config_path.is_file() and json.loads(config_path.read_text()) == request,
            "Existing cross-fit data, parameters, versions or settings differ; use a new --output-dir")
        require((output / "fold_assignments.csv").is_file()
            and file_sha256(output / "fold_assignments.csv") == request["fold_assignments_sha256"], "Saved partitions changed")
    else:
        create_empty_output_dir(output)
        save_json(config_path, request)
        (output / "fold_assignments.csv").write_bytes(assignment_bytes)
    config_hash = file_sha256(config_path)
    # Check every existing configuration before changing any completion metadata.
    reusable = {feature: completed_configuration(output / feature, config_hash) for feature in feature_sets}
    if all(reusable.values()) and (output / "manifest.json").is_file():
        saved_root = json.loads((output / "manifest.json").read_text())
        require(saved_root["run_config_sha256"] == config_hash, "Incompatible root manifest")
        if saved_root["status"] == "complete":
            require(saved_root["configurations"] == {feature: file_sha256(output / feature / "manifest.json") for feature in feature_sets},
                "Configuration manifests changed")
            _verify_sources(request)
            print("Verified completed RF cross-fit panel retained", flush=True)
            return output
    root_manifest = {"status": "partial", "run_config_sha256": config_hash, "configurations": {}, "interpretation": INTERPRETATION}
    save_json(output / "manifest.json", root_manifest)
    for feature in feature_sets:
        directory = output / feature
        if reusable[feature]:
            print(f"{feature}: verified completed cross-fit retained", flush=True)
        else:
            directory.mkdir(exist_ok=True)
            save_json(directory / "manifest.json", {"status": "partial", "run_config_sha256": config_hash})
            started = perf_counter()
            result = run_repeated_group_crossfit(records, get_feature_columns(feature), params,
                n_splits=5, n_repeats=5, split_seed=7, model_seed=7, repeated_splits=splits)
            predictions = result.record_predictions
            for repeat in range(1, 6):
                column = f"repeat_{repeat}_fold"
                require(np.array_equal(predictions[column], assignments[column]), "Feature-set partitions changed")
            require(len(result.fold_diagnostics) == 25, "Expected 25 RF fits per configuration")
            predictions.insert(0, "feature_set", feature)
            summary = aggregate_km_risk(predictions, 5, sparse_min_records)
            rankings = build_km_rankings(summary)
            agreement = build_km_agreement_metrics(summary)
            tables = {"record_oof_predictions": predictions, "fold_diagnostics": pd.DataFrame(result.fold_diagnostics),
                "km_risk_summary": summary, "km_rankings": rankings, "crossfit_metrics": build_crossfit_metrics(predictions, 5),
                "priority_segments": build_priority_segments(summary),
                "observed_priority_segments": rankings.loc[rankings.observed_top5].sort_values("observed_rank_eligible"),
                "km_agreement_metrics": pd.DataFrame([{"scope": scope, **metrics} for scope, metrics in agreement.items()])}
            for name, table in tables.items():
                save_dataframe(directory / f"{name}.csv", table, float_format="%.17g")
            _verify_sources(request)
            save_json(directory / "manifest.json", {"status": "complete", "feature_set": feature, "run_config_sha256": config_hash,
                "seconds": perf_counter() - started, "n_fitted_models": 25, "n_unique_partitions": len(set(result.partitions)),
                "files": {f"{name}.csv": file_sha256(directory / f"{name}.csv") for name in tables}})
        root_manifest["configurations"][feature] = file_sha256(directory / "manifest.json")
        save_json(output / "manifest.json", root_manifest)
    _verify_sources(request)
    root_manifest["status"] = "complete"
    root_manifest["files"] = {"run_config.json": config_hash, "fold_assignments.csv": request["fold_assignments_sha256"]}
    save_json(output / "manifest.json", root_manifest)
    return output


def load_completed_rankings(output):
    """validate the cached run before exporting comparisons or redrawing figures."""
    output = resolve_project_path(output)
    request = json.loads((output / "run_config.json").read_text())
    config_hash = file_sha256(output / "run_config.json")
    manifest = json.loads((output / "manifest.json").read_text())
    require(manifest["status"] == "complete" and manifest["run_config_sha256"] == config_hash, "Cross-fit panel is incomplete or changed")
    require(file_sha256(output / "fold_assignments.csv") == request["fold_assignments_sha256"], "Saved partitions changed")
    _verify_sources(request)
    frames = []
    assignments = pd.read_csv(output / "fold_assignments.csv", float_precision="round_trip")
    for feature in request["feature_sets"]:
        directory = output / feature
        require(file_sha256(directory / "manifest.json") == manifest["configurations"][feature], "Configuration manifest changed")
        require(completed_configuration(directory, config_hash), f"Incomplete configuration: {feature}")
        predictions = pd.read_csv(directory / "record_oof_predictions.csv", float_precision="round_trip")
        for column in assignments.columns:
            require(np.array_equal(predictions[column], assignments[column]), f"Record/fold identity differs: {feature}/{column}")
        frames.append(pd.read_csv(directory / "km_rankings.csv", float_precision="round_trip").assign(feature_set=feature))
    return request, pd.concat(frames, ignore_index=True)


def summarize_final_crossfit(output_dir=DEFAULT_OUTPUT, figure_feature_sets=("BASE_KM_RS500",), skip_figures=False,
        satellite_path=DEFAULT_BACKGROUND_PATH, satellite_extent=None, dpi=400, overwrite=False):
    """only read cached OOF: compare all configurations and optionally draw selected figures."""
    from .risk_map_plots import plot_observed_predicted_map, plot_longitudinal_risk_profile, plot_observed_predicted_km_scatter
    from .satellite_background import ensure_landsat_background

    output = resolve_project_path(output_dir)
    request, rankings = load_completed_rankings(output)
    if not skip_figures:
        require(set(figure_feature_sets) <= set(request["feature_sets"]), "Requested figures have no completed configuration")
    comparison = output / "comparison"
    comparison_files = ("rankings_by_configuration.csv", "ranking_comparison.csv", "top5_comparison.csv", "configuration_agreement.csv", "analysis.json")
    if comparison.exists() and any(comparison.iterdir()):
        require(overwrite, "Comparative outputs exist; use --overwrite-comparisons to redraw from intact cached runs")
        require(set(path.name for path in comparison.iterdir()) <= set(comparison_files), "Unrecognized comparative files; use a new output directory")
    for feature in (() if skip_figures else figure_feature_sets):
        figures = output / feature / "figures"
        require(not figures.exists() or not any(figures.iterdir()) or overwrite, f"Figures exist: {figures}; use --overwrite-comparisons")
    wide, top5, agreement = compare_km_rankings(rankings)
    comparison.mkdir(exist_ok=True)
    for name, table in (("rankings_by_configuration", rankings), ("ranking_comparison", wide), ("top5_comparison", top5), ("configuration_agreement", agreement)):
        save_dataframe(comparison / f"{name}.csv", table, float_format="%.17g")
    # Common limits across configurations preserve visual comparability. A sparse
    # Km with one HI record must not determine the supported-segment color scale;
    # over-range values remain plotted and are indicated by the colorbar extension.
    scores = ["observed_high_risk_proportion", "predicted_high_risk_probability"]
    upper = float(rankings[scores].to_numpy().max())
    supported = rankings.loc[~rankings.sparse_support]
    map_upper = max(.1, float(np.ceil(supported[scores].to_numpy().max() * 10) / 10))
    axis_limits = tuple((0., max(float(supported[column].max()) * 1.05, np.finfo(float).eps)) for column in scores)
    generated, background = [], None
    background_hash = None
    if not skip_figures and request["coordinates_available"] and satellite_path is not None:
        path = resolve_project_path(satellite_path)
        if path.is_file():
            config = RfRiskMapConfig(satellite_path=path, satellite_extent=satellite_extent)
            background, extent = ensure_landsat_background(config)
            background_hash = {str(background): file_sha256(background)}
        else:
            warnings.warn(f"Map background absent: {path}; tables, profiles and scatters remain available", RuntimeWarning)
    if not skip_figures and not request["coordinates_available"]:
        warnings.warn("Coordinates unavailable: maps skipped; longitudinal profiles and scatters do not require them", RuntimeWarning)
    for feature in (() if skip_figures else figure_feature_sets):
        summary = rankings.loc[rankings.feature_set.eq(feature)].drop(columns="feature_set")
        figures = output / feature / "figures"
        figures.mkdir(exist_ok=True)
        if background is not None:
            generated.extend(plot_observed_predicted_map(summary, background, extent, figures / "observed_vs_predicted_map", dpi=dpi,
                feature_set=feature, sparse_min_records=request["sparse_min_records"], value_limits=(0., map_upper)))
        generated.extend(plot_longitudinal_risk_profile(summary, figures / "longitudinal_risk_profile", dpi=dpi,
            feature_set=feature, sparse_min_records=request["sparse_min_records"], value_limits=(0., upper * 1.05)))
        generated.extend(plot_observed_predicted_km_scatter(summary, build_km_agreement_metrics(summary), figures / "observed_vs_predicted_km_scatter", dpi=dpi,
            feature_set=feature, sparse_min_records=request["sparse_min_records"], axis_limits=axis_limits))
    _verify_sources(request)
    if background_hash:
        require(all(file_sha256(path) == digest for path, digest in background_hash.items()), "Map background changed while rendering")
    save_json(comparison / "analysis.json", {"run_config_sha256": file_sha256(output / "run_config.json"),
        "feature_sets": request["feature_sets"], "figure_feature_sets": [] if skip_figures else list(figure_feature_sets),
        "map_background_sha256": background_hash, "map_extent": list(extent) if background is not None else None,
        "map_color_limits": [0., map_upper], "map_color_scale_basis": "Maximum observed/predicted score among supported Kms across configurations, rounded up to 0.1; over-range sparse Kms indicated by colorbar extension",
        "scatter_axis_limits": axis_limits, "interpretation": INTERPRETATION,
        "files": {str(path.relative_to(output)): file_sha256(path) for path in [*(comparison / name for name in comparison_files if name != "analysis.json"), *generated]}})
    return comparison
