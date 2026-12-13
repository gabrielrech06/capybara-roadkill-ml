# build, fit and save the XGBoost binary classifier.

from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from ..balancing import apply_classification_balance, compute_scale_pos_weight
from ..labels import compute_thresholds, create_risk_labels
from ..metrics import classification_metrics, select_threshold_by_f1
from .common import predict_binary_probability, save_joblib_model


class XGB:
    """implement the XGBoost search, binary fitting and model persistence."""

    name = "xgb"

    def display_name(self) -> str:
        """return the classifier name stored in tuning metadata."""
        return "XGBoost"

    def default_n_trials(self) -> int:
        """return the default number of Optuna trials for this classifier."""
        return 100

    def suggest_params(self, trial) -> dict[str, Any]:
        """sample the existing classifier search space from an Optuna trial."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        params["imbalance_strategy"] = trial.suggest_categorical("imbalance_strategy", ["smote", "scale_pos_weight"])
        if params["imbalance_strategy"] == "scale_pos_weight":
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 10.0)
        return params

    def fit_training(self, params: dict[str, Any], X_train, y_train_raw, seed: int, **_unused):
        """fit using only training observations, without selecting a probability threshold."""
        import xgboost as xgb

        risk_thresholds = compute_thresholds(y_train_raw)
        y_train = create_risk_labels(y_train_raw, risk_thresholds)
        if np.unique(y_train).size < 2:
            raise ValueError("Training risk labels collapsed to a single class.")

        strategy = str(params.get("imbalance_strategy", params.get("balance_strategy", "none")))
        X_train_fit, y_train_fit, balance_meta = apply_classification_balance(X_train, y_train, strategy, seed)
        scale_pos_weight = None
        if strategy == "scale_pos_weight":
            scale_pos_weight = float(params.get("scale_pos_weight", compute_scale_pos_weight(y_train)))

        model_params = {
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "learning_rate": float(params["learning_rate"]),
            "subsample": float(params.get("subsample", 1.0)),
            "colsample_bytree": float(params.get("colsample_bytree", 1.0)),
            "reg_alpha": float(params.get("reg_alpha", 0.0)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "random_state": seed,
            "eval_metric": "logloss",
            "n_jobs": -1,
        }

        if scale_pos_weight is not None:
            model_params["scale_pos_weight"] = float(scale_pos_weight)
        elif "scale_pos_weight" in params:
            model_params["scale_pos_weight"] = float(params["scale_pos_weight"])

        model = xgb.XGBClassifier(**model_params)
        model.fit(X_train_fit, y_train_fit)

        return {"model": model, "risk_thresholds": risk_thresholds, "balance": balance_meta}

    def fit_binary(self, params: dict[str, Any], split, seed: int, **_unused):
        """fit on training data and choose the decision threshold using validation F1-HI."""
        artifacts = self.fit_training(params, split.X_train, split.y_train_raw, seed)
        model = artifacts["model"]
        y_val = create_risk_labels(split.y_val_raw, artifacts["risk_thresholds"])
        y_test = create_risk_labels(split.y_test_raw, artifacts["risk_thresholds"])
        y_prob_val = predict_binary_probability(model, split.X_val)
        threshold, best_f1 = select_threshold_by_f1(y_val, y_prob_val)
        y_prob_test = predict_binary_probability(model, split.X_test)
        
        return {
            **artifacts,
            "decision_threshold": threshold,
            "best_val_f1": best_f1,
            "val_metrics": classification_metrics(y_val, y_prob_val, threshold, km_values=split.km_val),
            "test_metrics": classification_metrics(y_test, y_prob_test, threshold, km_values=split.km_test),
            "y_val": y_val,
            "y_test": y_test,
            "y_prob_val": y_prob_val,
            "y_prob_test": y_prob_test,
        }


    def save(self, artifacts: dict[str, Any], output_dir: Path, suffix: str | None = None) -> dict[str, Path]:
        """save the fitted classifier and return its artifact paths."""
        return {"model_path": save_joblib_model(self.name, artifacts["model"], output_dir, suffix=suffix)}
