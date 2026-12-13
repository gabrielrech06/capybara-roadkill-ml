# calculate classification metrics and select probability thresholds.

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def _binary_inputs(y_true, y_prob):
    """reject invalid labels or probabilities before selecting a cutoff or scoring."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(y_prob, dtype=float)

    if labels.ndim != 1 or probabilities.ndim != 1 or not len(labels) or len(labels) != len(probabilities):
        raise ValueError("Binary labels and probabilities must be nonempty aligned vectors.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels must be 0 (LI) or 1 (HI).")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1.")

    return labels.astype(int), probabilities


def select_threshold_by_f1(y_true, y_prob) -> tuple[float, float]:
    """maximize F1-HI over observed probability thresholds and the endpoints, when scores tie, prefer the candidate closest to 0.5."""
    y_true, y_prob = _binary_inputs(y_true, y_prob)
    candidate_thresholds = np.unique(np.concatenate(([0.0], y_prob, [1.0])))

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidate_thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

        if score > best_f1 or (abs(score - best_f1) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)):
            best_f1 = float(score)
            best_threshold = float(threshold)
    
    return best_threshold, best_f1


def top_k_km_recall(km_values, y_true, y_score, k: int = 5) -> float:
    """measure overlap between the top-k observed and predicted kilometer means."""
    df = pd.DataFrame(
        {
            "Km": np.asarray(km_values),
            "real": np.asarray(y_true, dtype=float),
            "pred": np.asarray(y_score, dtype=float),
        }
    )

    grouped = df.groupby("Km", as_index=False).agg(real_mean=("real", "mean"), pred_mean=("pred", "mean"))
    if grouped.empty:
        return float("nan")
    
    k_eff = min(k, len(grouped))
    real_top = set(grouped.sort_values(["real_mean", "Km"], ascending=[False, True]).head(k_eff)["Km"])
    pred_top = set(grouped.sort_values(["pred_mean", "Km"], ascending=[False, True]).head(k_eff)["Km"])

    return float(len(real_top & pred_top) / k_eff) if k_eff else float("nan")


def classification_metrics(y_true, y_prob, threshold: float, km_values=None) -> dict[str, float]:
    """calculate binary performance and optional top-five kilometer overlap."""
    y_true, y_prob = _binary_inputs(y_true, y_prob)

    if not np.isfinite(threshold):
        raise ValueError("The decision threshold must be finite.")

    y_pred = (y_prob >= threshold).astype(int)
    unique = np.unique(y_true)
    auc_roc = roc_auc_score(y_true, y_prob) if unique.size > 1 else float("nan")
    auc_pr = average_precision_score(y_true, y_prob, pos_label=1) if unique.size > 1 else float("nan")

    result = {
        "auc_roc": float(auc_roc),
        "auc_pr": float(auc_pr),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_high_risk": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_low_risk": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "precision_high_risk": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_high_risk": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_low_risk": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_low_risk": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
    }
    
    if km_values is not None:
        result["top5_km_recall"] = top_k_km_recall(km_values, y_true, y_prob, k=5)

    return result


def classification_objective_score(y_true, y_prob) -> float:
    """return the AUC-ROC tuning objective, or NaN for a single-class target."""

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))
