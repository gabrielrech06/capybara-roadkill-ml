# apply training-only class balancing and calculate positive-class weights.

from __future__ import annotations
import numpy as np


def apply_classification_balance(X_train, y_train, strategy: str | None, seed: int):
    """apply SMOTE to fitting data when requested and return its balance metadata."""

    strategy = strategy or "none"
    n_before = int(len(y_train))
    metadata = {
        "strategy": strategy,
        "applied": False,
        "n_before": n_before,
        "n_after": n_before,
    }
    
    if strategy != "smote":
        return X_train, y_train, metadata

    from imblearn.over_sampling import SMOTE

    y_arr = np.asarray(y_train, dtype=int)
    values, counts = np.unique(y_arr, return_counts=True)
    if len(values) < 2:
        metadata["reason"] = "single class"
        return X_train, y_train, metadata
    
    min_count = int(np.min(counts))
    if min_count < 2:
        metadata["reason"] = "minority class has fewer than 2 samples"
        return X_train, y_train, metadata

    smote = SMOTE(random_state=seed, k_neighbors=min(5, min_count - 1))
    X_fit, y_fit = smote.fit_resample(X_train, y_arr)

    metadata["applied"] = True
    metadata["n_after"] = int(len(y_fit))
    return X_fit, y_fit, metadata


def compute_scale_pos_weight(y_train) -> float:
    """return the negative-to-positive class ratio, with a minimum weight of one."""
    y_arr = np.asarray(y_train, dtype=int)
    pos = int(np.sum(y_arr == 1))
    neg = int(np.sum(y_arr == 0))
    
    if pos == 0:
        return 1.0
    return float(max(1.0, neg / pos))
