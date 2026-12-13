# adapt saved parameters, positive-class probabilities and model persistence.

from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from ..config import get_model_filename
from ..reporting import ensure_dir


TUNING_METADATA_KEYS = frozenset({
    "model", "objective_metric", "feature_sets", "n_trials", "cv_folds",
    "cv_seed", "training_seed", "sampler", "sampler_seed", "tuning_partition",
    "split_seed", "split_path", "intensity_cutoff", "study_name", "best_trial",
    "best_value", "n_completed_trials", "mean_auc_500m", "mean_auc_1km",
})


def extract_best_params(payload: dict[str, Any]) -> dict[str, Any]:
    """read a training config, tuning export or flat estimator parameter payload."""
    while "params_payload" in payload:
        payload = payload["params_payload"]
    params = payload.get("best_params", payload.get("params", payload))
    return {key: value for key, value in params.items() if key not in TUNING_METADATA_KEYS}


def layers_from_best_params(best_params: dict[str, Any]) -> list[int]:
    """reconstruct MLP layers from the explicit architecture parameters."""
    if "n_layers" not in best_params or "hidden_units" not in best_params:
        raise ValueError("MLP architecture requires n_layers and hidden_units.")
    n_layers = int(best_params["n_layers"])
    hidden_units = int(best_params["hidden_units"])
    return [hidden_units] * n_layers


def predict_positive_class_probability(model, X) -> np.ndarray:
    """extract the probability column corresponding to class 1 from a classifier."""
    probabilities = np.asarray(model.predict_proba(X), dtype=float)

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(f"predict_proba returned invalid shape: {probabilities.shape}")
    
    classes = np.asarray(getattr(model, "classes_", []))
    positive_indices = np.where(classes == 1)[0]
    positive_index = int(positive_indices[0]) if positive_indices.size else 1

    return probabilities[:, positive_index].astype(float)


def predict_binary_probability(model, X) -> np.ndarray:
    """return positive-class probabilities from a sklearn or sigmoid Keras classifier."""

    if hasattr(model, "predict_proba"):
        return predict_positive_class_probability(model, X)
    
    return np.asarray(model.predict(X, verbose=0), dtype=float).reshape(-1)


def save_joblib_model(model_name: str, model, output_dir: Path, suffix: str | None = None) -> Path:
    """create the output directory and serialize a tree classifier with joblib."""
    import joblib

    output_dir = ensure_dir(output_dir)
    model_path = output_dir / get_model_filename(model_name, suffix=suffix)
    joblib.dump(model, model_path)
    return model_path
