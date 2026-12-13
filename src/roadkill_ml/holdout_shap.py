# shared helpers for explaining and rendering saved holdout models.

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from .config import resolve_project_path
from .models.common import extract_best_params
from .publication_style import FEATURE_LABELS
from .shap_analysis import (
    encode_tree_routing,
    get_positive_class_shap_values,
    get_positive_expected_value,
    patch_xgboost_ubjson_base_score_for_shap,
    positive_class_probability,
    restore_xgboost_ubjson_base_score_patch,
)


TREE_ADDITIVITY_ATOL = 2e-3
SHAP_X_AXIS_LABEL = "SHAP value for predicted HI probability"


def internal_config_path(feature_set: str, model: str, reports_dir: str | Path) -> Path:
    """resolve the saved internal training configuration for a predictor set and model."""
    return resolve_project_path(reports_dir) / "holdout_evaluation" / feature_set / model / "config.json"


def load_internal_params(feature_set: str, model: str, reports_dir: str | Path) -> dict[str, Any]:
    """read the canonical hyperparameters stored in the internal evaluation config."""
    config_path = internal_config_path(feature_set, model, reports_dir)
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    if payload.get("feature_set") != feature_set or payload.get("model") != model:
        raise ValueError(f"Internal training config does not match {feature_set}/{model}: {config_path}")
    if payload.get("metric") != "roc" or int(payload.get("seed", -1)) != 7 or int(payload.get("n_seeds", -1)) != 30:
        raise ValueError(f"Internal training config is not the canonical 30-seed ROC run: {config_path}")

    return extract_best_params(payload["params_payload"])


def deterministic_background_positions(n_rows: int, size: int, seed: int) -> np.ndarray:
    """sample sorted, distinct background positions with a seeded NumPy generator."""
    if n_rows < 1:
        raise ValueError("Cannot sample a SHAP background from an empty frame.")

    n_selected = min(int(size), int(n_rows))
    generator = np.random.default_rng(int(seed))
    return np.sort(generator.choice(n_rows, size=n_selected, replace=False).astype(int))


def _strict_tree_explain(model, X_background, X_explain, predictions: np.ndarray) -> tuple[np.ndarray, float, float, str]:
    """explain tree-model HI probabilities and check interventional SHAP additivity."""
    import shap

    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1} or len(classes) != 2:
        raise ValueError("Tree SHAP requires binary classes 0 (LI) and 1 (HI).")
    positive_index = int(np.flatnonzero(classes == 1)[0])
    if hasattr(model, "get_booster") and positive_index != 1:
        raise ValueError("Binary XGBoost's single SHAP output must correspond to class 1.")
    original_decode = patch_xgboost_ubjson_base_score_for_shap() if hasattr(model, "get_booster") else None

    try:
        # Match the float32 inputs evaluated internally by these tree estimators.
        explainer = shap.TreeExplainer(model, data=X_background.astype(np.float32), model_output="probability", feature_perturbation="interventional")
        explain_input = X_explain.astype(np.float32)
        if not hasattr(model, "get_booster"):
            explain_input = encode_tree_routing(explainer, X_background, X_explain)
        raw_values = explainer.shap_values(explain_input)
    finally:
        restore_xgboost_ubjson_base_score_patch(original_decode)

    values = get_positive_class_shap_values(raw_values, n_samples=len(X_explain), n_features=X_explain.shape[1], positive_class_index=positive_index)
    base_value = get_positive_expected_value(explainer, positive_class_index=positive_index)
    if base_value is None or not np.isfinite(base_value) or not np.isfinite(values).all():
        raise ValueError("TreeExplainer must provide finite SHAP values and an expected value.")
    reconstructed = float(base_value) + values.sum(axis=1)
    max_error = float(np.max(np.abs(reconstructed - np.asarray(predictions, dtype=float))))
    if not np.isfinite(max_error) or max_error > TREE_ADDITIVITY_ATOL:
        raise AssertionError(f"TreeExplainer probability additivity failed: max error {max_error:.6g}.")

    return values, float(base_value), max_error, "TreeExplainer"


def _shap_explanation(values: np.ndarray, X_display, selected_features: Sequence[str]):
    """build a SHAP display object from contributions and observed feature values."""
    import shap

    indices = [X_display.columns.get_loc(feature) for feature in selected_features]
    display = X_display.loc[:, list(selected_features)]
    return shap.Explanation(values=values[:, indices], data=display.to_numpy(dtype=float), feature_names=[FEATURE_LABELS[name] for name in selected_features])


def _plot_beeswarm_on_axis(
    ax,
    values: np.ndarray,
    X_display,
    selected_features: Sequence[str],
    fit_seed: int,
    xlim: tuple[float, float],
    color_bar: bool,
) -> None:
    """draw a deterministic beeswarm with the predictor order and axis settings."""
    import shap

    np.random.seed(fit_seed)
    shap.plots.beeswarm(
        _shap_explanation(values, X_display, selected_features),
        max_display=len(selected_features),
        order=np.arange(len(selected_features)),
        ax=ax,
        show=False,
        color_bar=color_bar,
        plot_size=None,
        group_remaining_features=False,
        s=16,
    )
    ax.set_xlim(*xlim)
    ax.set_xlabel(SHAP_X_AXIS_LABEL, fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9, pad=4)
    ax.grid(axis="x", alpha=0.12)
