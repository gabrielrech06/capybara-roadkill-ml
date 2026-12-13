# build, fit and save the Random Forest binary classifier.

from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from ..balancing import apply_classification_balance
from ..labels import compute_thresholds, create_risk_labels
from ..metrics import classification_metrics, select_threshold_by_f1
from .common import predict_binary_probability, save_joblib_model


class RF:
    """implement the Random Forest search, binary fitting and model persistence."""

    name = "rf"

    def display_name(self) -> str:
        """return the classifier name stored in tuning metadata."""
        return "RandomForest"

    def default_n_trials(self) -> int:
        """return the default number of Optuna trials for this classifier."""
        return 100

    def suggest_params(self, trial) -> dict[str, Any]:
        """sample the existing classifier search space from an Optuna trial."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None] + list(range(3, 21))),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
        params["class_weight"] = trial.suggest_categorical("class_weight", ["balanced", None])

        return params

    def binary_balance_strategy(self, params: dict[str, Any]) -> str:
        """resolve class weighting or the saved resampling strategy for an RF fit."""
        if "class_weight" in params:
            return "class_weight" if params.get("class_weight") is not None else "smote"
        return str(params.get("imbalance_strategy", params.get("balance_strategy", "none")))

    def fit_training(self, params: dict[str, Any], X_train, y_train_raw, seed: int, **_unused):
        """fit using only training observations, without selecting a probability threshold."""
        from sklearn.ensemble import RandomForestClassifier

        risk_thresholds = compute_thresholds(y_train_raw)
        y_train = create_risk_labels(y_train_raw, risk_thresholds)
        if np.unique(y_train).size < 2:
            raise ValueError("Training risk labels collapsed to a single class.")

        strategy = self.binary_balance_strategy(params)
        X_train_fit, y_train_fit, balance_meta = apply_classification_balance(X_train, y_train, strategy, seed)

        model = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params.get("max_depth"),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", "sqrt"),
            class_weight=params.get("class_weight"),
            random_state=seed,
            n_jobs=-1,
        )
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
