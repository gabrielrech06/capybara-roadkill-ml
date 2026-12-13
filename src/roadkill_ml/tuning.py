# tune the complete 500 m and 1 km feature sets on the fixed training partition.

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pickle
import random
from types import SimpleNamespace
import numpy as np
from .config import (
    SPLIT_RANDOM_STATE, get_dataset_path, get_split_path, format_report_path,
    get_tuning_dir, get_tuning_params_path,
    validate_group, validate_metric, validate_model, validate_task,
)
from .data import load_dataset, load_fixed_split, select_feature_frame
from .labels import create_risk_labels
from .metrics import classification_objective_score
from .models import get_model
from .models.common import predict_binary_probability
from .reporting import ensure_dir, save_dataframe, save_json


TUNING_FEATURE_SETS = ("BASE_KM_RS500", "BASE_KM_RS1000")
CV_SEED = 7
CV_FOLDS = 5


@dataclass
class TuningConfig:
    """store search settings and the root for persistent studies and exports."""

    model: str
    task: str
    metric: str
    group: str
    seed: int = 7
    n_trials: int = 100
    cv_folds: int = CV_FOLDS
    data_dir: str | Path = "data"
    models_dir: str | Path = "models"
    isolate_mlp_trials: bool = False


def normalize_tuning_config(config: TuningConfig) -> TuningConfig:
    """validate the algorithm and the fixed 5-fold tuning protocol."""
    config.model = validate_model(config.model)
    config.task = validate_task(config.task)
    config.metric = validate_metric(config.task, config.metric)
    config.group = validate_group(config.group)
    if config.n_trials < 1:
        raise ValueError("n_trials must be a positive target of completed trials.")
    if config.cv_folds != CV_FOLDS:
        raise ValueError("Tuning requires exactly 5 stratified folds.")
    if config.isolate_mlp_trials and config.model != "mlp":
        raise ValueError("Trial isolation is only supported for MLP.")
    return config


def set_random_seed(seed: int):
    """seed Python and NumPy before tuning. estimator seeds remain fixed across evaluations."""
    random.seed(seed)
    np.random.seed(seed)


def make_cv_splits(labels):
    """materialize the same 5 stratified folds with seed 7 for every algorithm and trial."""
    from sklearn.model_selection import StratifiedKFold

    labels = np.asarray(labels, dtype=int).reshape(-1)
    if not np.array_equal(np.unique(labels), [0, 1]) or np.bincount(labels).min() < CV_FOLDS:
        raise ValueError("Both HI/LI classes need at least 5 training observations.")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    return tuple(cv.split(np.zeros(len(labels)), labels))


def prepare_tuning_data(config: TuningConfig):
    """select only saved training positions before preparing predictors or CV folds."""
    frame = load_dataset(get_dataset_path(config.data_dir))
    positions = load_fixed_split(frame, get_split_path(config.data_dir))["train"]
    training = frame.iloc[positions].copy()

    counts = training[["Count"]].copy()
    labels = training["Count"].gt(2).astype(int).to_numpy()
    features = {name: select_feature_frame(training, name) for name in TUNING_FEATURE_SETS}
    columns = list(dict.fromkeys(["Year", "Month", "Km", "Count", *features[TUNING_FEATURE_SETS[0]], *features[TUNING_FEATURE_SETS[1]]]))

    return SimpleNamespace(features=features, counts=counts, folds=make_cv_splits(labels), positions=positions, snapshot=training[columns])


def _iloc(obj, indices):
    """select local fold positions without using dataframe index labels."""
    return obj.iloc[indices] if hasattr(obj, "iloc") else np.asarray(obj)[indices]


def evaluate_fold(model_impl, params, X_train, y_train_raw, X_val, y_val_raw, seed: int) -> float:
    """fit on training data, then score HI probabilities without a cutoff or F1."""
    artifacts = scaler = X_eval = probabilities = y_eval = None
    is_mlp = model_impl.name == "mlp"

    try:
        artifacts = model_impl.fit_training(params, X_train, y_train_raw, seed, epochs=300, patience=20)
        scaler = artifacts.get("scaler")
        X_eval = scaler.transform(X_val) if scaler is not None else X_val
        probabilities = predict_binary_probability(artifacts["model"], X_eval)
        y_eval = create_risk_labels(y_val_raw, artifacts["risk_thresholds"])
        return float(classification_objective_score(y_eval, probabilities))
    finally:
        artifacts = scaler = X_eval = probabilities = y_eval = None
        if is_mlp:
            model_impl.release_training_resources()


def _iter_fold_scores(config, model_impl, data, params):
    """run the unchanged 10 fits in either the caller or a disposable worker."""
    for fold, (train_idx, eval_idx) in enumerate(data.folds, start=1):
        for name, scale in zip(TUNING_FEATURE_SETS, ("500m", "1km")):
            X = data.features[name]
            score = float(evaluate_fold(model_impl, params, _iloc(X, train_idx), _iloc(data.counts, train_idx), _iloc(X, eval_idx), _iloc(data.counts, eval_idx), seed=config.seed))
            if not np.isfinite(score):
                raise ValueError(f"Non-finite AUC-ROC for {name}, fold {fold}; the trial is incomplete.")
            yield name, scale, fold, score


def make_objective(config: TuningConfig, model_impl, data, on_suggest=None):
    """reuse one parameter suggestion across 5 folds and 2 equally weighted scales."""
    def objective(trial):
        """record each external fold AUC and maximize the mean of all ten evaluations."""
        params = model_impl.suggest_params(trial)
        if on_suggest is not None:
            on_suggest(trial)

        scores = {name: [] for name in TUNING_FEATURE_SETS}
        if config.isolate_mlp_trials:
            from .mlp_isolation import iter_isolated_mlp_scores

            evaluations = iter_isolated_mlp_scores(config, params, data, trial.number)
        else:
            evaluations = _iter_fold_scores(config, model_impl, data, params)

        try:
            for name, scale, fold, score in evaluations:
                scores[name].append(score)
                trial.set_user_attr(f"auc_{scale}_fold_{fold}", score)
        finally:
            evaluations.close()

        if any(len(scores[name]) != CV_FOLDS for name in TUNING_FEATURE_SETS):
            raise ValueError("An MLP/tuning trial must return all 10 fold AUCs before it can complete.")
        means = [float(np.mean(scores[name])) for name in TUNING_FEATURE_SETS]
        for scale, mean in zip(("500m", "1km"), means):
            trial.set_user_attr(f"mean_auc_{scale}", mean)

        return float(np.mean(means))

    return objective


def best_params_payload(config: TuningConfig, model_impl, params: dict) -> dict:
    """export reusable parameters with the objective and fixed partition metadata."""
    return {
        **params,
        "model": model_impl.display_name(),
        "objective_metric": "mean_fold_auc_roc_rs500_rs1000",
        "feature_sets": list(TUNING_FEATURE_SETS),
        "n_trials": config.n_trials, "cv_folds": CV_FOLDS, "cv_seed": CV_SEED,
        "training_seed": config.seed, "sampler": "TPESampler", "sampler_seed": config.seed,
        "tuning_partition": "global_training_only", "split_seed": SPLIT_RANDOM_STATE,
        "split_path": format_report_path(get_split_path(config.data_dir)), "intensity_cutoff": 2.,
    }


def study_protocol(config: TuningConfig, data) -> dict:
    """reject incompatible resumes using explicit training values and folds."""
    return {
        "model": config.model, "feature_sets": list(TUNING_FEATURE_SETS),
        "objective": "mean_fold_auc_roc_rs500_rs1000", "training_seed": config.seed,
        "cv_seed": CV_SEED, "cv_folds": CV_FOLDS, "target": "Count > 2",
        "training_positions": data.positions.tolist(),
        "training_columns": list(data.snapshot.columns), "training_values": data.snapshot.to_numpy().tolist(),
        "folds": [{"train": train.tolist(), "evaluation": evaluation.tolist()} for train, evaluation in data.folds],
        **({"mlp_early_stopping": {"fraction": .15, "seed": 7, "monitor": "val_loss", "mode": "min"}} if config.model == "mlp" else {}),
    }


def save_sampler(path: Path, sampler, last_trial: int):
    """save the local TPE random state so resuming does not restart sampling."""
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as stream:
        pickle.dump({"sampler": sampler, "last_trial": last_trial}, stream)
    temporary.replace(path)


def export_study(config: TuningConfig, model_impl, study):
    """export all attempted trials and the best completed trial without touching old studies."""
    directory = get_tuning_dir(config.models_dir, config.model)
    save_dataframe(directory / "trials.csv", study.trials_dataframe())

    completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
    if completed:
        best = study.best_trial
        payload = best_params_payload(config, model_impl, dict(best.params))
        payload.update({
            "study_name": study.study_name, "best_trial": best.number, "best_value": best.value,
            "n_completed_trials": len(completed),
            "mean_auc_500m": best.user_attrs["mean_auc_500m"], "mean_auc_1km": best.user_attrs["mean_auc_1km"],
        })
        save_json(get_tuning_params_path(config.models_dir, config.model), payload)


def run_tuning(config: TuningConfig):
    """resume a study until the completed-trial target."""
    config = normalize_tuning_config(config)
    set_random_seed(config.seed)
    import optuna

    data = prepare_tuning_data(config)
    model_impl = get_model(config.model)
    directory = ensure_dir(get_tuning_dir(config.models_dir, config.model))
    study_path = directory / "study.log"
    sampler_path = directory / "sampler.pkl"
    sampler_state = None
    if sampler_path.exists():
        with sampler_path.open("rb") as stream:
            sampler_state = pickle.load(stream)

    sampler = sampler_state["sampler"] if sampler_state else optuna.samplers.TPESampler(seed=config.seed)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(study_path)))
    study = optuna.create_study(study_name=f"tuning_{config.model}_auc_roc", direction="maximize", storage=storage, sampler=sampler, load_if_exists=True)
    protocol = study_protocol(config, data)

    if study.direction.name != "MAXIMIZE":
        raise ValueError("Saved study must maximize AUC-ROC.")
    if "protocol" not in study.user_attrs and not study.trials:
        study.set_user_attr("protocol", protocol)
    elif study.user_attrs.get("protocol") != protocol:
        raise ValueError("Saved study differs in training data, folds or protocol. use another models directory.")

    completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
    if study.trials and (sampler_state is None or sampler_state["last_trial"] < max((trial.number for trial in completed), default=-1)):
        raise ValueError("Saved sampler state is missing or older than completed trials. refusing to restart sampling.")
    if sampler_state is None:
        save_sampler(sampler_path, study.sampler, -1)

    # recover unfinished trials from the previous interrupted invocation.
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)

    objective = make_objective(config, model_impl, data, on_suggest=lambda trial: save_sampler(sampler_path, study.sampler, trial.number))
    try:
        while True:
            remaining = config.n_trials - len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
            if remaining <= 0:
                break

            study.optimize(objective, n_trials=remaining, n_jobs=1, gc_after_trial=True, callbacks=[lambda current, trial: save_sampler(sampler_path, current.sampler, trial.number)])
    finally:
        save_sampler(sampler_path, study.sampler, max((trial.number for trial in study.trials), default=-1))
        export_study(config, model_impl, study)

    return SimpleNamespace(study=study, params_path=get_tuning_params_path(config.models_dir, config.model), study_path=study_path)
