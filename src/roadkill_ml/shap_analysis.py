# adapt binary SHAP outputs and handle XGBoost base-score compatibility.

from __future__ import annotations
import re
import numpy as np


def single_sigmoid_shap_values(raw, n_samples, n_features):
    """accept only the verified single-input, single-HI-output GradientExplainer layouts."""
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError("Expected one input/output SHAP array for the sigmoid HI network.")
        raw = raw[0]
    values = np.asarray(raw, dtype=float)
    if values.shape == (n_samples, n_features, 1):
        values = values[:, :, 0]
    if values.shape != (n_samples, n_features) or not np.isfinite(values).all():
        raise ValueError(f"Invalid finite single-HI-output SHAP matrix: {values.shape}.")
    return values


def probability_reconstruction_errors(values, base_value, probabilities):
    """describe sampling error without imposing a TreeExplainer tolerance or correcting SHAP."""
    values, probabilities = np.asarray(values), np.asarray(probabilities)
    if (values.ndim != 2 or not len(values) or not np.isfinite(values).all()
            or probabilities.shape != (len(values),) or not np.isfinite(probabilities).all() or not np.isfinite(base_value)):
        raise ValueError("Reconstruction requires a finite base value and aligned probabilities.")
    reconstruction = base_value + values.sum(axis=1)
    absolute = np.abs(reconstruction - probabilities)
    return reconstruction, absolute, {
        "mean_abs_reconstruction_error": float(absolute.mean()),
        "median_abs_reconstruction_error": float(np.median(absolute)),
        "p95_abs_reconstruction_error": float(np.quantile(absolute, .95)),
        "max_additivity_error": float(absolute.max()),
        "max_abs_reconstruction_error": float(absolute.max()),
        "n_reconstructed_outside_probability_range": int(((reconstruction < 0) | (reconstruction > 1)).sum()),
    }


def encode_tree_routing(explainer, background, explain):
    """avoid C++ float32 threshold rounding while preserving every hybrid's routing."""
    # TreeSHAP's independent backend stores thresholds as float32. Integer ranks
    # and half-integer cuts are exact in that format. Feature coalitions are unchanged.
    original = np.concatenate([np.asarray(background, dtype=np.float32), np.asarray(explain, dtype=np.float32)])
    ranked = np.empty_like(original)
    tree = explainer.model
    predictions = tree.predict(original)
    for feature in range(original.shape[1]):
        unique = np.unique(original[:, feature]).astype(np.float64)
        ranked[:, feature] = np.searchsorted(unique, original[:, feature])
        nodes = tree.features == feature
        thresholds = tree.thresholds[nodes]
        cuts = np.searchsorted(unique, thresholds, side="right") - .5
        if not np.array_equal(unique[:, None] <= thresholds, np.arange(len(unique))[:, None] <= cuts):
            raise AssertionError("SHAP rank encoding changed a tree routing decision.")
        tree.thresholds[nodes] = cuts
    if not np.allclose(tree.predict(ranked), predictions, atol=1e-12, rtol=0):
        raise AssertionError("SHAP rank encoding changed predictions.")
    explainer.data = ranked[:len(background)]
    explainer.data_missing = np.isnan(explainer.data)
    tree.data, tree.data_missing = explainer.data, explainer.data_missing
    return ranked[len(background):]


def positive_class_probability(model, X) -> np.ndarray:
    """extract positive-class probabilities from tree or Keras prediction outputs."""

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim != 2 or proba.shape[1] < 2:
            raise ValueError(f"predict_proba returned unexpected shape: {proba.shape}")
        classes = np.asarray(model.classes_)
        indices = np.flatnonzero(classes == 1)
        if indices.size != 1 or classes.size != proba.shape[1]:
            raise ValueError("Classifier probabilities must identify exactly one HI class (1).")
        return proba[:, int(indices[0])]

    pred = model.predict(X, verbose=0)
    pred = np.asarray(pred)

    if pred.ndim == 2 and pred.shape[1] >= 2:
        return pred[:, 1]
    if pred.ndim == 2 and pred.shape[1] == 1:
        return pred[:, 0]
    if pred.ndim == 1:
        return pred


def get_positive_class_shap_values(shap_values, n_samples: int, n_features: int, positive_class_index: int = 1) -> np.ndarray:
    """select the positive-class SHAP matrix and require the expected sample/feature shape."""
    if isinstance(shap_values, list):
        if not shap_values:
            raise ValueError("SHAP returned an empty list.")
        selected = shap_values[positive_class_index] if len(shap_values) > positive_class_index else shap_values[0]
        values = np.asarray(selected)
    else:
        values = np.asarray(shap_values)

    if values.ndim == 3:
        if values.shape[0] == n_samples and values.shape[1] == n_features:
            class_index = positive_class_index if values.shape[2] > positive_class_index else 0
            values = values[:, :, class_index]
        elif values.shape[1] == n_samples and values.shape[2] == n_features:
            class_index = positive_class_index if values.shape[0] > positive_class_index else 0
            values = values[class_index, :, :]
        else:
            raise ValueError(f"SHAP returned unrecognized 3D shape: {values.shape}")
    elif values.ndim == 1 and n_features == 1:
        values = values.reshape(-1, 1)
    elif values.ndim != 2:
        raise ValueError(f"SHAP returned unexpected shape: {values.shape}")

    if values.shape != (n_samples, n_features):
        raise ValueError(f"Invalid SHAP shape: {values.shape}; expected {(n_samples, n_features)}.")
    return values


def get_positive_expected_value(explainer, positive_class_index: int = 1):
    """extract the requested class base value from scalar, list or array outputs."""
    expected_value = getattr(explainer, "expected_value", None)
    if expected_value is None:
        return None
    
    if isinstance(expected_value, list):
        selected = expected_value[positive_class_index] if len(expected_value) > positive_class_index else expected_value[0]
        return float(np.asarray(selected).reshape(-1)[0])
    
    expected_array = np.asarray(expected_value)
    if expected_array.ndim == 0:
        return float(expected_array)
    
    selected = expected_array[positive_class_index] if expected_array.size > positive_class_index else expected_array.reshape(-1)[0]
    return float(np.asarray(selected).reshape(-1)[0])


def patch_xgboost_ubjson_base_score_for_shap():
    """temporarily adapt bracketed XGBoost base scores for the SHAP UBJSON decoder."""
    try:
        import shap.explainers._tree as shap_tree
    except Exception:
        return None

    original_decode = shap_tree.decode_ubjson_buffer
    if getattr(original_decode, "_roadkill_shap_base_score_patch", False):
        return None

    def patched_decode_ubjson_buffer(fd):
        """decode the model and unwrap a bracketed scalar base-score string when present."""
        jmodel = original_decode(fd)
        try:
            learner_model_param = jmodel["learner"]["learner_model_param"]
            base_score = learner_model_param.get("base_score")
            if isinstance(base_score, str):
                match = re.fullmatch(r"\[([^\]]+)\]", base_score)
                if match:
                    learner_model_param["base_score"] = match.group(1)
        except Exception:
            pass
        return jmodel

    patched_decode_ubjson_buffer._roadkill_shap_base_score_patch = True
    shap_tree.decode_ubjson_buffer = patched_decode_ubjson_buffer
    return original_decode


def restore_xgboost_ubjson_base_score_patch(original_decode) -> None:
    """restore the original SHAP decoder when a compatibility patch was installed."""
    if original_decode is None:
        return
    try:
        import shap.explainers._tree as shap_tree
    except Exception:
        return
    shap_tree.decode_ubjson_buffer = original_decode
