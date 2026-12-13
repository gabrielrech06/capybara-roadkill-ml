# cross-fit grouped RF probabilities and summarize intensity and priorities by kilometer.

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import warnings
import numpy as np
import pandas as pd
from .balancing import apply_classification_balance
from .mapping_data import RF_PARAM_KEYS
from .models.common import predict_positive_class_probability


@dataclass(frozen=True)
class CrossFitResult:
    """store per-record OOF scores, fold diagnostics and repetition fold memberships."""

    record_predictions: Any
    fold_diagnostics: tuple[dict[str, Any], ...]
    partitions: tuple[tuple[tuple[int, ...], ...], ...]


def _default_rf_factory(params: dict[str, Any], seed: int):
    """construct a seeded RF estimator with the supplied cross-fit parameters."""
    from sklearn.ensemble import RandomForestClassifier
    fit_params = {key: value for key, value in params.items() if key in RF_PARAM_KEYS}
    return RandomForestClassifier(**fit_params, random_state=int(seed), n_jobs=-1)


def resolve_rf_binary_balance_strategy(params: dict[str, Any]) -> str:
    """resolve the saved RF class-weight or resampling convention."""

    if "class_weight" not in params:
        return "none"
    return "class_weight" if params.get("class_weight") is not None else "smote"


def _partition_membership(fold_ids: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """compare fold membership independently of the numerical fold labels."""
    fold_ids = np.asarray(fold_ids, dtype=int)
    partitions = sorted(tuple(np.flatnonzero(fold_ids == fold_number).tolist()) for fold_number in np.unique(fold_ids))
    return tuple(partitions)


def repeated_group_splits(records, n_splits=5, n_repeats=5, split_seed=7):
    """materialize the existing split convention once for reuse across feature sets."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = records["high_risk"].to_numpy(dtype=int)
    groups = records["group_id"].astype(str).to_numpy()
    repeats = []
    for repeat_index in range(int(n_repeats)):
        current_seed = int(split_seed) + repeat_index
        splitter = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=current_seed)
        repeats.append(tuple(splitter.split(np.zeros(len(records)), y, groups=groups)))
    return tuple(repeats)


def run_repeated_group_crossfit(
    records,
    feature_columns: Sequence[str],
    params: dict[str, Any],
    n_splits: int = 5,
    n_repeats: int = 5,
    split_seed: int = 7,
    model_seed: int = 7,
    estimator_factory: Callable[[dict[str, Any], int], Any] | None = None,
    repeated_splits=None,
) -> CrossFitResult:
    """produce repeated grouped OOF probabilities with fresh RF fits."""
    estimator_factory = estimator_factory or _default_rf_factory
    X = records[list(feature_columns)]
    y = records["high_risk"].to_numpy(dtype=int)
    groups = records["group_id"].astype(str).to_numpy()

    if np.unique(y).size != 2:
        raise ValueError("Cross-fitting requires both low-risk and high-risk rows.")
    if np.unique(groups).size < int(n_splits):
        raise ValueError("The number of Year-Month groups must be at least n_splits.")

    output = records[["record_id", "Year", "Month", "Km", "Count", "Latitude", "Longitude", "group_id", "high_risk"]].copy()
    fold_diagnostics: list[dict[str, Any]] = []
    partitions = []
    if repeated_splits is None:
        repeated_splits = repeated_group_splits(records, n_splits, n_repeats, split_seed)
    if len(repeated_splits) != int(n_repeats) or any(len(folds) != int(n_splits) for folds in repeated_splits):
        raise ValueError("Shared splits do not match the requested folds and repetitions")

    for repeat_index in range(int(n_repeats)):
        repeat_number = repeat_index + 1
        current_split_seed = int(split_seed) + repeat_index
        probabilities = np.full(len(records), np.nan, dtype=float)
        fold_ids = np.full(len(records), -1, dtype=int)

        for fold_index, (train_index, test_index) in enumerate(repeated_splits[repeat_index]):
            fold_number = fold_index + 1
            if not np.array_equal(np.sort(np.concatenate((train_index, test_index))), np.arange(len(records))):
                raise ValueError("Each fold must contain disjoint training/evaluation rows covering the dataset")
            train_groups = set(groups[train_index])
            test_groups = set(groups[test_index])
            overlap = train_groups.intersection(test_groups)

            if overlap:
                raise AssertionError(f"Year-Month leakage detected in repeat {repeat_number}, fold {fold_number}: {sorted(overlap)}")
            if np.unique(y[train_index]).size != 2:
                raise ValueError(f"Training labels collapsed to one class in repeat {repeat_number}, fold {fold_number}.")
            
            current_model_seed = int(model_seed) + repeat_index * int(n_splits) + fold_index
            print(f"Cross-fitting repeat {repeat_number}/{n_repeats}, fold {fold_number}/{n_splits} (split seed {current_split_seed}, model seed {current_model_seed})")

            balance_strategy = resolve_rf_binary_balance_strategy(params)
            X_train = X.iloc[train_index]
            y_train = y[train_index]
            X_train_fit, y_train_fit, _ = apply_classification_balance(X_train, y_train, balance_strategy, current_model_seed)

            estimator = estimator_factory(params, current_model_seed)
            estimator.fit(X_train_fit, y_train_fit)
            fold_probabilities = predict_positive_class_probability(estimator, X.iloc[test_index])
            diagnostic = {
                "repeat": repeat_number,
                "fold": fold_number,
                "split_seed": current_split_seed,
                "model_seed": current_model_seed,
                "n_train": int(len(train_index)),
                "n_test": int(len(test_index)),
                "n_train_groups": int(len(train_groups)),
                "n_test_groups": int(len(test_groups)),
                "train_prevalence": float(np.mean(y[train_index])),
                "test_prevalence": float(np.mean(y[test_index])),
                "group_overlap_count": 0,
            }

            if not np.isfinite(fold_probabilities).all() or np.any((fold_probabilities < 0) | (fold_probabilities > 1)):
                raise ValueError(f"Invalid probabilities in repeat {repeat_number}, fold {fold_number}.")
            if np.isfinite(probabilities[test_index]).any() or np.any(fold_ids[test_index] != -1):
                raise AssertionError(f"Rows were predicted more than once in repeat {repeat_number}.")
            
            probabilities[test_index] = fold_probabilities
            fold_ids[test_index] = fold_number
            fold_diagnostics.append(diagnostic)

        if not np.isfinite(probabilities).all() or np.any(fold_ids < 1):
            raise AssertionError(f"Repeat {repeat_number} did not produce exactly one prediction for every row.")
        
        output[f"repeat_{repeat_number}_fold"] = fold_ids
        output[f"repeat_{repeat_number}_probability"] = probabilities
        partitions.append(_partition_membership(fold_ids))

    probability_columns = [f"repeat_{idx}_probability" for idx in range(1, int(n_repeats) + 1)]
    probability_matrix = output[probability_columns].to_numpy(dtype=float)
    output["oof_probability_mean"] = probability_matrix.mean(axis=1)
    output["oof_probability_sd"] = probability_matrix.std(axis=1, ddof=1) if n_repeats > 1 else 0.0

    if n_repeats > 1 and len(set(partitions)) == 1:
        warnings.warn("All repeated StratifiedGroupKFold partitions were identical.", RuntimeWarning)

    return CrossFitResult(output, tuple(fold_diagnostics), tuple(partitions))


def wilson_interval(successes, totals, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """calculate Wilson proportion intervals, returning NaN where support is zero."""
    successes = np.asarray(successes, dtype=float)
    totals = np.asarray(totals, dtype=float)

    if np.any(totals <= 0):
        raise ValueError("Wilson intervals require totals > 0.")
    
    proportion = successes / totals
    denominator = 1.0 + z**2 / totals
    center = (proportion + z**2 / (2.0 * totals)) / denominator
    half_width = z * np.sqrt(proportion * (1.0 - proportion) / totals + z**2 / (4.0 * totals**2)) / denominator
    return np.clip(center - half_width, 0.0, 1.0), np.clip(center + half_width, 0.0, 1.0)


def aggregate_km_risk(record_predictions, n_repeats: int, sparse_min_records: int = 10):
    """average record scores by kilometer and attach observed intensity and support flags."""
    repeat_columns = [f"repeat_{idx}_probability" for idx in range(1, int(n_repeats) + 1)]
    aggregation: dict[str, tuple[str, str]] = {
        "n_records": ("high_risk", "size"),
        "high_risk_records": ("high_risk", "sum"),
        "observed_high_risk_proportion": ("high_risk", "mean"),
        "predicted_high_risk_probability": ("oof_probability_mean", "mean"),
        "Latitude": ("Latitude", "first"),
        "Longitude": ("Longitude", "first"),
    }

    for idx, column in enumerate(repeat_columns, start=1):
        aggregation[f"repeat_{idx}_km_probability"] = (column, "mean")
    summary = record_predictions.groupby("Km", as_index=False).agg(**aggregation).sort_values("Km").reset_index(drop=True)
    low, high = wilson_interval(summary["high_risk_records"], summary["n_records"])
    summary["observed_wilson_low"] = low
    summary["observed_wilson_high"] = high

    repeat_km_columns = [f"repeat_{idx}_km_probability" for idx in range(1, int(n_repeats) + 1)]
    repeat_values = summary[repeat_km_columns].to_numpy(dtype=float)
    summary["predicted_repeat_sd"] = repeat_values.std(axis=1, ddof=1) if n_repeats > 1 else 0.0
    summary["predicted_repeat_min"] = repeat_values.min(axis=1)
    summary["predicted_repeat_max"] = repeat_values.max(axis=1)
    summary["sparse_support"] = summary["n_records"] < int(sparse_min_records)

    return summary


def build_priority_segments(km_summary, all_eligible: bool = False):
    """rank the five supported kilometers by mean score and count repeated Top-5 membership."""
    required = {
        "Km",
        "n_records",
        "observed_high_risk_proportion",
        "predicted_high_risk_probability",
        "sparse_support",
    }
    missing = sorted(required - set(km_summary.columns))

    if missing:
        raise ValueError(f"Km risk summary is missing priority-ranking columns: {missing}")
    if km_summary["Km"].duplicated().any():
        raise ValueError("Km risk summary must contain unique Kms for priority ranking.")

    repeat_specs: list[tuple[int, str]] = []
    for column in km_summary.columns:
        if not column.startswith("repeat_") or not column.endswith("_km_probability"):
            continue

        token = column.removeprefix("repeat_").removesuffix("_km_probability")
        if not token.isdigit():
            raise ValueError(f"Invalid repeated Km probability column: {column}")
        
        repeat_specs.append((int(token), column))
    
    repeat_specs.sort()
    if not repeat_specs:
        raise ValueError("Priority ranking requires repeated Km probability columns.")
    
    expected_repeats = list(range(1, len(repeat_specs) + 1))
    if [index for index, _column in repeat_specs] != expected_repeats:
        raise ValueError("Repeated Km probability columns must be consecutively numbered from 1.")

    supported = km_summary.loc[~km_summary["sparse_support"].astype(bool)].copy()
    if len(supported) < 5:
        raise ValueError("Priority ranking requires at least five Kms with adequate support.")
    
    numeric_columns = ["Km", "n_records", "observed_high_risk_proportion", "predicted_high_risk_probability", *(column for _index, column in repeat_specs)]
    numeric = supported[numeric_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Priority ranking columns must contain finite numeric values.")

    top5_counts = {int(km): 0 for km in supported["Km"]}
    for _repeat_index, column in repeat_specs:
        repeat_top5 = supported.sort_values([column, "Km"], ascending=[False, True], kind="mergesort").head(5)
        for km in repeat_top5["Km"]:
            top5_counts[int(km)] += 1

    ranking = supported.sort_values(["predicted_high_risk_probability", "Km"], ascending=[False, True], kind="mergesort")
    if not all_eligible:
        ranking = ranking.head(5)
    output = ranking[["Km", "predicted_high_risk_probability", "observed_high_risk_proportion", "n_records"]].rename(columns={"predicted_high_risk_probability": "predicted_score"})
    output.insert(0, "rank", np.arange(1, len(output) + 1, dtype=int))

    output["top5_count"] = output["Km"].map(lambda value: top5_counts[int(value)]).astype(int)
    output["n_repeats"] = len(repeat_specs)
    output["top5_frequency"] = output["top5_count"] / output["n_repeats"]
    output["Km"] = output["Km"].astype(int)
    output["n_records"] = output["n_records"].astype(int)

    return output.reset_index(drop=True)


def build_km_rankings(km_summary):
    """retain all Kms, with separate all-Km and support-qualified ordinal ranks."""
    ranking = km_summary.copy()
    eligible = ~ranking.sparse_support
    for prefix, score in (("observed", "observed_high_risk_proportion"), ("predicted", "predicted_high_risk_probability")):
        for suffix, block in (("all", ranking), ("eligible", ranking.loc[eligible])):
            ordered = block.sort_values([score, "Km"], ascending=[False, True], kind="mergesort")
            ranks = dict(zip(ordered.Km, range(1, len(ordered) + 1)))
            ranking[f"{prefix}_rank_{suffix}"] = ranking.Km.map(ranks).astype("Int64")
        ranking[f"{prefix}_top5"] = ranking[f"{prefix}_rank_eligible"].le(5).fillna(False)
    frequencies = build_priority_segments(km_summary, all_eligible=True).set_index("Km")
    ranking["top5_count"] = ranking.Km.map(frequencies.top5_count).astype("Int64")
    ranking["top5_frequency"] = ranking.Km.map(frequencies.top5_frequency)
    return ranking.sort_values("Km").reset_index(drop=True)


def compare_km_rankings(rankings):
    """compare the same supported Kms by key; no hypothesis tests or seed selection."""
    from itertools import combinations

    configurations = list(rankings.feature_set.unique())
    if rankings.duplicated(["feature_set", "Km"]).any():
        raise ValueError("Duplicate configuration/Km in ranking comparison")
    reference = rankings.loc[rankings.feature_set.eq(configurations[0])].set_index("Km").sort_index()
    wide = reference[["n_records", "observed_high_risk_proportion", "sparse_support", "observed_rank_all", "observed_rank_eligible"]].copy()
    top5_rows, agreement_rows = [], []
    blocks = {}
    for feature in configurations:
        block = rankings.loc[rankings.feature_set.eq(feature)].set_index("Km").sort_index()
        pd.testing.assert_frame_equal(block[wide.columns[:5]], reference[wide.columns[:5]], check_dtype=False, check_exact=True)
        blocks[feature] = block.loc[~block.sparse_support]
        for column in ("predicted_high_risk_probability", "predicted_rank_all", "predicted_rank_eligible", "predicted_repeat_sd", "top5_count", "top5_frequency"):
            wide[f"{feature}__{column}"] = block[column]
        observed = block.loc[block.observed_top5].sort_values("observed_rank_eligible").index.tolist()
        predicted = block.loc[block.predicted_top5].sort_values("predicted_rank_eligible").index.tolist()
        overlap = sorted(set(observed) & set(predicted))
        top5_rows.append({"feature_set": feature, "observed_top5": ";".join(map(str, observed)),
            "predicted_top5": ";".join(map(str, predicted)), "overlap_kms": ";".join(map(str, overlap)),
            "overlap_count": len(overlap), "overlap_fraction": len(overlap) / 5})
    for left, right in combinations(configurations, 2):
        a, b = blocks[left], blocks[right]
        # Spearman uses average ranks for tied scores, unlike the deterministic
        # Km tie-break used to construct an operational priority list.
        x = a.predicted_high_risk_probability.rank(method="average")
        y = b.predicted_high_risk_probability.rank(method="average")
        rho = float(x.corr(y)) if x.nunique() > 1 and y.nunique() > 1 else float("nan")
        top_a, top_b = set(a.index[a.predicted_top5]), set(b.index[b.predicted_top5])
        agreement_rows.append({"reference_feature_set": left, "compared_feature_set": right, "n_km": len(a),
            "spearman_rank_correlation": rho, "top5_overlap_count": len(top_a & top_b),
            "top5_overlap_fraction": len(top_a & top_b) / 5,
            "top5_overlap_kms": ";".join(map(str, sorted(top_a & top_b)))})
    return wide.reset_index(), pd.DataFrame(top5_rows), pd.DataFrame(agreement_rows,
        columns=["reference_feature_set", "compared_feature_set", "n_km", "spearman_rank_correlation",
            "top5_overlap_count", "top5_overlap_fraction", "top5_overlap_kms"])


def build_crossfit_metrics(record_predictions, n_repeats: int):
    """calculate discrimination, prevalence and calibration diagnostics per repeat and ensemble."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    y = record_predictions["high_risk"].to_numpy(dtype=int)
    probability_specs = [
        ("repeat", idx, record_predictions[f"repeat_{idx}_probability"].to_numpy(dtype=float))
        for idx in range(1, int(n_repeats) + 1)
    ]
    probability_specs.append(("ensemble_mean", "", record_predictions["oof_probability_mean"].to_numpy(dtype=float)))
    rows = []

    for scope, repeat, probabilities in probability_specs:
        rows.append(
            {
                "scope": scope,
                "repeat": repeat,
                "n_records": int(len(y)),
                "prevalence": float(np.mean(y)),
                "mean_predicted_probability": float(np.mean(probabilities)),
                "prediction_minus_prevalence": float(np.mean(probabilities) - np.mean(y)),
                "auc_roc": float(roc_auc_score(y, probabilities)),
                "auc_pr": float(average_precision_score(y, probabilities)),
                "brier_score": float(brier_score_loss(y, probabilities)),
                "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
            }
        )
    return pd.DataFrame(rows)


def build_km_agreement_metrics(km_summary) -> dict[str, dict[str, float | int]]:
    """compare observed and predicted kilometer intensity for all and supported segments."""
    results: dict[str, dict[str, float | int]] = {}
    for label, subset in (("all_km", km_summary), ("supported_km", km_summary.loc[~km_summary["sparse_support"]])):
        observed = subset["observed_high_risk_proportion"].to_numpy(dtype=float)
        predicted = subset["predicted_high_risk_probability"].to_numpy(dtype=float)
        weights = subset["n_records"].to_numpy(dtype=float)
        error = predicted - observed
        correlation = float(np.corrcoef(observed, predicted)[0, 1]) if len(subset) > 1 else float("nan")
        observed_ranks = subset["observed_high_risk_proportion"].rank(method="average").to_numpy(dtype=float)
        predicted_ranks = subset["predicted_high_risk_probability"].rank(method="average").to_numpy(dtype=float)

        if len(subset) > 1 and np.ptp(observed_ranks) > 0.0 and np.ptp(predicted_ranks) > 0.0:
            spearman = float(np.corrcoef(observed_ranks, predicted_ranks)[0, 1])
        else:
            spearman = float("nan")

        results[label] = {
            "n_km": int(len(subset)),
            "weighted_mean_error": float(np.average(error, weights=weights)),
            "weighted_mae": float(np.average(np.abs(error), weights=weights)),
            "weighted_rmse": float(np.sqrt(np.average(error**2, weights=weights))),
            "pearson_correlation": correlation,
            "spearman_rank_correlation": spearman,
        }
    
    return results
