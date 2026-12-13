# apply the fixed intensity definition to positive collision counts.

from __future__ import annotations
from typing import Mapping
import numpy as np

GLOBAL_CLASS = "__global__"
INTENSITY_CUTOFF = 2.0


def _as_count_array(y_raw):
    """extract numeric counts from a dataframe, series or array-like input."""
    if hasattr(y_raw, "columns") and "Count" in y_raw.columns:
        return y_raw["Count"].to_numpy(dtype=float)
    if hasattr(y_raw, "to_numpy"):
        return y_raw.to_numpy(dtype=float)
    return np.asarray(y_raw, dtype=float)


def compute_thresholds(y_raw_train) -> dict[str, float]:
    """validate positive integer counts and return the fixed cutoff."""
    counts = _as_count_array(y_raw_train)
    if not np.isfinite(counts).all() or (counts < 1).any() or (counts != np.floor(counts)).any():
        raise ValueError("Count must contain finite positive integers (positive records only).")
    return {GLOBAL_CLASS: INTENSITY_CUTOFF}


def create_risk_labels(y_raw, thresholds: Mapping[str, float]) -> np.ndarray:
    """label counts strictly above the supplied threshold as higher intensity."""
    counts = _as_count_array(y_raw)
    threshold = float(thresholds.get(GLOBAL_CLASS, 0.0))
    return (counts > threshold).astype(int)


def make_initial_risk_stratification(counts) -> np.ndarray:
    """stratify using the same Count > 2 definition as fitting and evaluation."""
    return create_risk_labels(counts, compute_thresholds(counts))
