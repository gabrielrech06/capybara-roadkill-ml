# build, fit and save the mlp binary classifier.

from __future__ import annotations
from pathlib import Path
from typing import Any
import gc
import warnings
import numpy as np
from ..balancing import compute_scale_pos_weight
from ..config import get_model_filename, get_scaler_filename
from ..labels import compute_thresholds, create_risk_labels
from ..metrics import classification_metrics, select_threshold_by_f1
from ..reporting import ensure_dir
from .common import layers_from_best_params, predict_binary_probability


EARLY_STOPPING_FRACTION = .15
EARLY_STOPPING_SEED = 7


def early_stopping_indices(y_train) -> tuple[np.ndarray, np.ndarray]:
    """reserve 15% of the supplied training labels, stratified with fixed seed 7."""
    from sklearn.model_selection import train_test_split

    labels = np.asarray(y_train, dtype=int).reshape(-1)
    train, stopping = train_test_split(
        np.arange(len(labels)), test_size=EARLY_STOPPING_FRACTION,
        stratify=labels, random_state=EARLY_STOPPING_SEED,
    )
    return np.sort(train), np.sort(stopping)


class MLP:
    """implement the TensorFlow MLP search, binary fitting and model/scaler persistence."""

    name = "mlp"

    def display_name(self) -> str:
        """return the classifier name stored in tuning metadata."""
        return "MLP_TensorFlow"

    def default_n_trials(self) -> int:
        """return the default number of Optuna trials for this classifier."""
        return 100

    def suggest_params(self, trial) -> dict[str, Any]:
        """sample the existing classifier search space from an Optuna trial."""

        params = {
            "n_layers": trial.suggest_int("n_layers", 1, 5),
            "hidden_units": trial.suggest_categorical("hidden_units", [8, 16, 32, 64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
            "optimizer": trial.suggest_categorical("optimizer", ["Adam", "AdamW"]),
        }
        params["loss_function"] = trial.suggest_categorical("loss_function", ["WeightedBCE", "FocalLoss"])
        params["balance_strategy"] = trial.suggest_categorical("balance_strategy", ["smote", "pos_weight"])

        if params["loss_function"] == "FocalLoss":
            params["gamma"] = trial.suggest_float("gamma", 1.0, 5.0)

        return params

    def _reset_runtime(self, seed: int):
        """reset NumPy, Python and TensorFlow seeds and clear the previous Keras session."""
        import random
        import tensorflow as tf

        self.configure_runtime()
        np.random.seed(seed)
        random.seed(seed)
        tf.random.set_seed(seed)
        tf.keras.backend.clear_session()

    def configure_runtime(self):
        """configure GPU allocation before seed setting or diagnostics initialize TF."""
        import tensorflow as tf

        for device in tf.config.list_physical_devices("GPU"):
            if not tf.config.experimental.get_memory_growth(device):
                try:
                    tf.config.experimental.set_memory_growth(device, True)
                except (RuntimeError, ValueError) as exc:
                    warnings.warn(f"Cannot enable TensorFlow GPU memory growth: {exc}", RuntimeWarning)

    def release_training_resources(self):
        """clear Keras caches after the caller has dropped model references."""
        import tensorflow as tf

        try:
            tf.keras.backend.clear_session(free_memory=False)
        finally:
            gc.collect()

    def _build_model(self, params: dict[str, Any], input_dim: int, seed: int, pos_weight: float | None = None):
        """build a sigmoid MLP with the saved architecture, optimizer and weighted binary loss."""
        import tensorflow as tf

        tf.random.set_seed(seed)
        layers = layers_from_best_params(params)
        dropout = float(params.get("dropout", params.get("dropout_rate", 0.0)))
        learning_rate = float(params.get("learning_rate", 1e-3))
        weight_decay = float(params.get("weight_decay", 0.0))
        optimizer_name = params.get("optimizer", "AdamW")

        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(input_dim,)))
        kernel_regularizer = tf.keras.regularizers.l2(weight_decay) if optimizer_name == "Adam" else None
        for units in layers:
            model.add(tf.keras.layers.Dense(int(units), activation="relu", kernel_regularizer=kernel_regularizer))
            model.add(tf.keras.layers.Dropout(dropout))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

        optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay) if optimizer_name == "AdamW" else tf.keras.optimizers.Adam(learning_rate=learning_rate)
        loss_name = params.get("loss_function", "binary_crossentropy")

        if loss_name == "FocalLoss":
            gamma = float(params.get("gamma", 2.0))
            weight = float(pos_weight) if pos_weight is not None else 1.0

            def weighted_focal(y_true, y_pred):
                """calculate focal binary loss with the configured positive-class weight."""
                y_true_f = tf.cast(y_true, tf.float32)
                y_pred_f = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
                pt = y_true_f * y_pred_f + (1.0 - y_true_f) * (1.0 - y_pred_f)
                ce = -(weight * y_true_f * tf.math.log(y_pred_f) + (1.0 - y_true_f) * tf.math.log(1.0 - y_pred_f))

                return tf.reduce_mean(tf.pow(1.0 - pt, gamma) * ce)

            loss = weighted_focal
        else:
            weight = float(pos_weight) if pos_weight is not None else 1.0

            def weighted_bce(y_true, y_pred):
                """calculate binary cross-entropy with the configured positive-class weight."""
                y_true_f = tf.cast(y_true, tf.float32)
                y_pred_f = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
                loss_value = -(weight * y_true_f * tf.math.log(y_pred_f)+ (1.0 - y_true_f) * tf.math.log(1.0 - y_pred_f))
                return tf.reduce_mean(loss_value)
            
            loss = weighted_bce

        model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy", tf.keras.metrics.AUC(curve="ROC", name="auc_roc"), tf.keras.metrics.AUC(curve="PR", name="auc_pr")], jit_compile=False)
        return model

    def fit_training(self, params: dict[str, Any], X_train, y_train_raw, seed: int, epochs: int = 300, patience: int = 20):
        """fit using training data only, with an unresampled internal stopping subset."""
        try:
            return self._fit_training(params, X_train, y_train_raw, seed, epochs, patience)
        except BaseException:
            self.release_training_resources()
            raise

    def _fit_training(self, params, X_train, y_train_raw, seed, epochs, patience):
        """keep fit-local references out of the public exception cleanup frame."""
        import tensorflow as tf
        from sklearn.preprocessing import StandardScaler

        self._reset_runtime(seed)
        risk_thresholds = compute_thresholds(y_train_raw)
        y_train = create_risk_labels(y_train_raw, risk_thresholds).reshape(-1)
        if np.unique(y_train).size < 2:
            raise ValueError("Training risk labels collapsed to a single class.")

        train_indices, stopping_indices = early_stopping_indices(y_train)
        X_weights = X_train.iloc[train_indices] if hasattr(X_train, "iloc") else np.asarray(X_train)[train_indices]
        X_stopping = X_train.iloc[stopping_indices] if hasattr(X_train, "iloc") else np.asarray(X_train)[stopping_indices]
        y_stopping = y_train[stopping_indices]
        y_train = y_train[train_indices]
        strategy = str(params.get("imbalance_strategy", params.get("balance_strategy", "smote")))
        scaler = StandardScaler()

        X_train_model = scaler.fit_transform(X_weights)
        X_stopping_model = scaler.transform(X_stopping)

        if strategy == "smote":
            from imblearn.over_sampling import SMOTE

            _, counts = np.unique(y_train, return_counts=True)
            minority_count = int(np.min(counts))
            if minority_count < 2:
                raise ValueError("SMOTE requires minority class count >= 2 in train labels.")
            smote_k_neighbors = min(5, minority_count - 1)
            smote = SMOTE(random_state=seed, k_neighbors=smote_k_neighbors)
            X_train_fit, y_train_fit = smote.fit_resample(X_train_model, y_train)
            pos_weight = 1.0
            balance_meta = {
                "strategy": strategy,
                "applied": True,
                "n_before": int(len(y_train)),
                "n_after": int(len(y_train_fit)),
                "smote_k_neighbors": int(smote_k_neighbors),
                "effective_pos_weight": pos_weight,
            }
        else:
            X_train_fit = X_train_model
            y_train_fit = y_train
            pos_weight = float(params.get("pos_weight", compute_scale_pos_weight(y_train)))
            balance_meta = {"strategy": strategy, "applied": False, "effective_pos_weight": pos_weight}

        model_params = {**params, "balance_strategy": strategy, "pos_weight": pos_weight}
        model = history = stopping = None
        try:
            model = self._build_model(model_params, input_dim=X_train_fit.shape[1], seed=seed, pos_weight=pos_weight)
            stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=patience, restore_best_weights=True)

            history = model.fit(X_train_fit, np.asarray(y_train_fit, dtype=float), validation_data=(X_stopping_model, y_stopping),
                                epochs=int(params.get("epochs", epochs)), batch_size=int(params.get("batch_size", 64)),
                                callbacks=[stopping], verbose=0)
            val_losses = np.asarray(history.history.get("val_loss", []), dtype=float)
            if not val_losses.size or not np.isfinite(val_losses).all():
                raise ValueError("MLP history must contain finite val_loss for internal early stopping.")

            result = {
                "model": model, "scaler": scaler, "risk_thresholds": risk_thresholds,
                "balance": balance_meta,
                "early_stopping": {
                    "fraction": EARLY_STOPPING_FRACTION, "seed": EARLY_STOPPING_SEED,
                    "n_fit": len(train_indices), "n_validation": len(stopping_indices),
                    "best_val_loss": float(val_losses.min()),
                },
            }
            return result
        finally:
            if model is not None:
                attached_history = getattr(model, "history", None)
                if attached_history is not None:
                    attached_history.set_model(None)
                model.history = None

            if history is not None:
                history.set_model(None)

            if stopping is not None:
                stopping.set_model(None)
                stopping.best_weights = None
            attached_history = history = stopping = None
            model = None

    def fit_binary(self, params: dict[str, Any], split, seed: int, epochs: int = 300, patience: int = 20):
        """fit with internal early stopping, then select the cutoff and evaluate."""
        artifacts = self.fit_training(params, split.X_train, split.y_train_raw, seed, epochs=epochs, patience=patience)
        model, scaler = artifacts["model"], artifacts["scaler"]
        y_val = create_risk_labels(split.y_val_raw, artifacts["risk_thresholds"])
        y_test = create_risk_labels(split.y_test_raw, artifacts["risk_thresholds"])
        X_val_model = scaler.transform(split.X_val)
        X_test_model = scaler.transform(split.X_test)

        y_prob_val = predict_binary_probability(model, X_val_model)
        threshold, best_f1 = select_threshold_by_f1(y_val, y_prob_val)
        y_prob_test = predict_binary_probability(model, X_test_model)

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
        """save the fitted Keras model and its training-fitted scaler when available."""
        import joblib

        output_dir = ensure_dir(output_dir)
        model = artifacts["model"]
        model_path = output_dir / get_model_filename(self.name, suffix=suffix)
        model.save(str(model_path))
        saved_paths = {"model_path": model_path}
        scaler = artifacts.get("scaler")
        if scaler is not None:
            scaler_path = output_dir / get_scaler_filename(suffix=suffix)
            joblib.dump(scaler, scaler_path)
            saved_paths["scaler_path"] = scaler_path
        return saved_paths
