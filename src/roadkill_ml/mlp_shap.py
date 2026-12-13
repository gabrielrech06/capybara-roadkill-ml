# explain saved sigmoid MLPs with Expected Gradients in disposable GPU processes.

from __future__ import annotations
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings
import joblib
import numpy as np
import pandas as pd
from .artifact_paths import create_empty_output_dir
from .config import get_dataset_path, get_split_path, resolve_project_path
from .data import load_dataset, split_train_val_test
from .final_shap import DEFAULT_OUTPUT, DEFAULT_REPORTS, FEATURE_SETS, compare_rankings, importance_tables, sha256, summarize
from .holdout_shap import deterministic_background_positions, load_internal_params
from .metrics import classification_metrics
from .mlp_isolation import run_isolated_mlp_task
from .models.common import layers_from_best_params
from .reporting import save_dataframe, save_json
from .shap_analysis import probability_reconstruction_errors, single_sigmoid_shap_values
from .validation import require


DEFAULT_MLP_OUTPUT = f"{DEFAULT_REPORTS}/mlp_shap"


@dataclass(frozen=True)
class GradientSettings:
    nsamples: int = 1000
    rseed: int = 7
    batch_size: int = 64
    check_determinism: bool = False
    max_reconstruction_p95: float | None = None

    def validate(self):
        require(self.nsamples > 0 and self.batch_size > 0 and self.rseed >= 0, "Invalid GradientExplainer sampling settings")
        if self.max_reconstruction_p95 is not None:
            require(np.isfinite(self.max_reconstruction_p95) and self.max_reconstruction_p95 >= 0,
                "A user-defined P95 criterion must be a finite nonnegative probability difference")


def load_mlp_artifacts(model_path, scaler_path, columns, params):
    """called inside the GPU child only; never refit the scaler or compile losses."""
    import tensorflow as tf

    scaler = joblib.load(scaler_path)
    require(scaler.n_features_in_ == len(columns) and list(scaler.feature_names_in_) == list(columns),
        "The saved scaler does not match the original ordered feature set")
    require(np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all(),
        "The saved scaler contains invalid parameters")
    model = tf.keras.models.load_model(model_path, compile=False)
    require(len(model.inputs) == 1 and len(model.outputs) == 1 and tuple(model.input_shape[1:]) == (len(columns),),
        "Expected one tabular input with the centralized feature order")
    require(tuple(model.output_shape[1:]) == (1,) and model.layers[-1].activation.__name__ == "sigmoid",
        "The saved MLP output must be a single sigmoid P(HI=1), not logits or a two-class vector")
    hidden = [layer.units for layer in model.layers[:-1] if isinstance(layer, tf.keras.layers.Dense)]
    dropout = [layer.rate for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
    require(hidden == layers_from_best_params(params) and dropout == [params["dropout"]] * params["n_layers"],
        "Saved MLP architecture differs from its final hyperparameters")
    return model, scaler


def sigmoid_probabilities(model, X):
    """match the final pipeline's default prediction batch size and verify the HI head."""
    result = np.asarray(model.predict(X, batch_size=32, verbose=0), dtype=float)
    require(result.shape == (len(X), 1) and np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all(),
        "Expected finite sigmoid HI probabilities with shape (n_records, 1)")
    return result[:, 0]


def gradient_values(inference, background, X_test, settings):
    """no fallback explainer and no post-hoc adjustment of sampled contributions."""
    import shap

    explainer = shap.GradientExplainer(inference, background, batch_size=settings.batch_size, local_smoothing=0)
    try:
        raw = explainer.shap_values(X_test, nsamples=settings.nsamples, rseed=settings.rseed)
        values = single_sigmoid_shap_values(raw, len(X_test), X_test.shape[1])
        repeat_error = None
        if settings.check_determinism:
            repeat = single_sigmoid_shap_values(
                explainer.shap_values(X_test, nsamples=settings.nsamples, rseed=settings.rseed), len(X_test), X_test.shape[1])
            repeat_error = float(np.abs(values - repeat).max())
        return values, repeat_error
    finally:
        explainer = None


def _seed_paths(output, feature_set, seed):
    directory = output / "runs" / feature_set / f"seed_{seed}"
    return directory, output / "explanations" / f"mlp_{feature_set}_seed_{seed}.npz"


def explain_mlp_seed(task, output):
    """one seed per spawned child: configure GPU, load, explain, persist, clear, exit."""
    settings = GradientSettings(**task["request"]["gradient"])
    request = task["request"]
    directory, array_path = _seed_paths(output, request["feature_set"], request["fit_seed"])
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = scaler = inference = inputs = runtime = None
    try:
        import tensorflow as tf
        from .models.mlp import MLP

        runtime = MLP()
        runtime.configure_runtime()
        gpus = tf.config.list_physical_devices("GPU")
        require(bool(gpus), "No TensorFlow GPU found; MLP SHAP does not silently fall back to CPU")
        tf.keras.utils.set_random_seed(settings.rseed)
        tf.config.experimental.enable_op_determinism()
        model, scaler = load_mlp_artifacts(request["model_path"], request["scaler_path"], request["feature_names"], task["params"])
        # The scaler was fit on the permitted internal fitting rows during training.
        background = np.asarray(scaler.transform(task["background"]), dtype=np.float32)
        X_test = np.asarray(scaler.transform(task["X_test"]), dtype=np.float32)
        require(np.isfinite(background).all() and np.isfinite(X_test).all(), "Nonfinite transformed MLP inputs")
        loaded_predictions = sigmoid_probabilities(model, X_test)
        expected = task["test_metrics"]
        actual = classification_metrics(task["y_test"], loaded_predictions, task["decision_threshold"])
        metric_errors = {key: abs(actual[key] - expected[key]) for key in expected}
        require(all(np.isfinite(error) and error < 1e-12 for error in metric_errors.values()),
            f"Loaded model/scaler do not reproduce the saved final test metrics: {metric_errors}")
        # A Functional inference view shares all saved weights. The nested call fixes
        # training=False even when SHAP calls model([tensor]) without that argument.
        inputs = tf.keras.Input(shape=(X_test.shape[1],), dtype=model.inputs[0].dtype)
        # GradientExplainer passes a list even for a single input. Declare the same
        # structure so Keras does not warn about a tensor-versus-list mismatch.
        inference = tf.keras.Model([inputs], model(inputs, training=False))
        predictions = sigmoid_probabilities(inference, X_test)
        background_predictions = sigmoid_probabilities(inference, background)
        repeated_predictions = sigmoid_probabilities(inference, X_test)
        require(np.array_equal(predictions, repeated_predictions), "Inference is not deterministic with Dropout disabled")
        wrapper_error = float(np.abs(predictions - loaded_predictions).max())
        wrapper_actual = classification_metrics(task["y_test"], predictions, task["decision_threshold"])
        require(all(abs(wrapper_actual[key] - expected[key]) < 1e-12 for key in expected),
            "The inference view changed the saved test metrics")
        values, repeat_error = gradient_values(inference, background, X_test, settings)
        base = float(background_predictions.mean())
        reconstruction, absolute_errors, diagnostics = probability_reconstruction_errors(values, base, predictions)
        quality = "review_required"
        if settings.max_reconstruction_p95 is not None:
            quality = "within_user_limit" if diagnostics["p95_abs_reconstruction_error"] <= settings.max_reconstruction_p95 else "exceeds_user_limit"
        if repeat_error is not None and repeat_error != 0:
            quality = "determinism_failed"
        require(sha256(request["model_path"]) == request["model_sha256"] and sha256(request["scaler_path"]) == request["scaler_sha256"],
            "Model or scaler changed during explanation")
        temporary = array_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, shap_values=values, base_value=base, probability_hi=predictions,
                loaded_probability_hi=loaded_predictions, reconstructed_probability_hi=reconstruction,
                absolute_reconstruction_error=absolute_errors, test_row_positions=np.asarray(request["test_global_positions"]),
                feature_names=np.asarray(request["feature_names"], dtype=str))
        temporary.replace(array_path)
        features, groups = importance_tables(values, request["feature_names"], "mlp", request["feature_set"], request["fit_seed"])
        save_dataframe(directory / "importance.csv", features, float_format="%.17g")
        save_dataframe(directory / "groups.csv", groups, float_format="%.17g")
        check = {"model": "mlp", "feature_set": request["feature_set"], "fit_seed": request["fit_seed"],
            "model_path": request["model_path"], "scaler_path": request["scaler_path"], "model_sha256": request["model_sha256"],
            "scaler_sha256": request["scaler_sha256"], "n_background": len(background), "n_test": len(X_test), "n_features": X_test.shape[1],
            "positive_class": 1, "class_index": 0, "sigmoid_output_index": 0, "base_value": base, "max_saved_metric_error": max(metric_errors.values()),
            "seconds": perf_counter() - started, "explainer": "GradientExplainer", "method": "Expected Gradients",
            "model_output": "probability", "feature_perturbation": "expected_gradients", "nsamples": settings.nsamples,
            "rseed": settings.rseed, "batch_size": settings.batch_size, "local_smoothing": 0,
            "training": False, "tf_deterministic_ops": True,
            "inference_wrapper_max_difference": wrapper_error, "determinism_checked": settings.check_determinism,
            "determinism_max_difference": repeat_error, "quality_status": quality, **diagnostics}
        # Written last: a partial .npz or CSV is never treated as a completed seed.
        save_json(directory / "complete.json", {"request": request, "validation": check,
            "sha256": {"explanation": sha256(array_path), "importance": sha256(directory / "importance.csv"), "groups": sha256(directory / "groups.csv")}})
        (directory / "failure.json").unlink(missing_ok=True)
        return {"feature_set": request["feature_set"], "fit_seed": request["fit_seed"]}
    finally:
        model = scaler = inference = inputs = None
        if runtime is not None:
            runtime.release_training_resources()


def read_completed_seed(output, task):
    """resume only matching sampling settings, assets, records and intact seed files."""
    request = task["request"]
    directory, array_path = _seed_paths(output, request["feature_set"], request["fit_seed"])
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    saved = json.loads(marker.read_text())
    require(saved["request"] == request, f"Completed seed settings differ: {directory}; use a new output directory")
    for key, path in (("explanation", array_path), ("importance", directory / "importance.csv"), ("groups", directory / "groups.csv")):
        require(path.is_file() and sha256(path) == saved["sha256"][key], f"Completed seed artifact missing or changed: {path}")
    return (pd.read_csv(directory / "importance.csv", float_precision="round_trip"),
        pd.read_csv(directory / "groups.csv", float_precision="round_trip"), saved["validation"])


def export_completed(output, tasks, completed=None):
    if completed is None:
        completed = [record for task in tasks if (record := read_completed_seed(output, task)) is not None]
    if not completed:
        return [], None, None
    features = pd.concat([record[0] for record in completed], ignore_index=True)
    groups = pd.concat([record[1] for record in completed], ignore_index=True)
    checks = [record[2] for record in completed]
    save_dataframe(output / "importance_by_seed.csv", features, float_format="%.17g")
    save_dataframe(output / "group_importance_by_seed.csv", groups, float_format="%.17g")
    save_dataframe(output / "validation_by_seed.csv", pd.DataFrame(checks), float_format="%.17g")
    return checks, features, groups


def run_mlp_shap(output_dir=DEFAULT_MLP_OUTPUT, reports_dir=DEFAULT_REPORTS, data_dir="data", tree_dir=DEFAULT_OUTPUT,
        n_seeds=30, feature_sets=FEATURE_SETS, settings=GradientSettings(), resume=False, workers=1):
    """only MLP computation; trees supply record identities and are never recalculated."""
    settings.validate()
    require(workers == 1, "MLP uses exactly one disposable GPU worker; --workers 4 is for trees only")
    require(n_seeds in (1, 30), "Use seed 7 for the pilot or all seeds 7–36")
    require(feature_sets and len(set(feature_sets)) == len(feature_sets) and set(feature_sets) <= set(FEATURE_SETS), "Invalid prioritized feature sets")
    output, reports, tree = (resolve_project_path(path).resolve() for path in (output_dir, reports_dir, tree_dir))
    require(not output.is_relative_to(tree) and not tree.is_relative_to(output), "MLP and tree output directories must be separate")
    tree_meta = json.loads((tree / "analysis.json").read_text())
    frame = load_dataset(get_dataset_path(data_dir))
    dataset_hash, split_hash = sha256(get_dataset_path(data_dir)), sha256(get_split_path(data_dir))
    for name, digest in (("DataCapybaraMain.csv", dataset_hash), ("split_70_15_15_seed7.json", split_hash)):
        require([value for path, value in tree_meta["source_sha256"].items() if Path(path).name == name] == [digest], "Tree and MLP data/split differ")
    positions = deterministic_background_positions(850, 100, 7)
    require(tree_meta["background_train_positions"] == positions.tolist() and tree_meta["background_seed"] == 7
        and tree_meta["n_background"] == 100 and tree_meta["n_test"] == 183 and tree_meta["positive_class"] == 1,
        "Tree reference does not use the required fixed background and HI protocol")
    tasks, source_hashes, raw_features = [], {str(tree / "analysis.json"): sha256(tree / "analysis.json")}, {}
    for feature in feature_sets:
        split = split_train_val_test(frame, feature, split_path=get_split_path(data_dir))
        require(split.index_test.tolist() == tree_meta["test_global_positions"]
            and split.index_train[positions].tolist() == tree_meta["background_global_positions"], "Tree/MLP record order differs")
        raw_features[feature] = split.X_test.assign(row_position=split.index_test)
        feature_path = tree / "feature_values" / f"{feature}.csv"
        source_hashes[str(feature_path)] = sha256(feature_path)
        saved_X = pd.read_csv(feature_path, float_precision="round_trip")
        require(list(saved_X.columns) == list(raw_features[feature].columns) and np.array_equal(saved_X.to_numpy(), raw_features[feature].to_numpy()),
            "Original feature values differ from the saved tree analysis")
        params = load_internal_params(feature, "mlp", reports)
        report = reports / "holdout_evaluation" / feature / "mlp"
        for path in (report / "config.json", report / "metrics_by_seed.csv"):
            source_hashes[str(path)] = sha256(path)
        rows = pd.read_csv(report / "metrics_by_seed.csv", float_precision="round_trip")
        require(len(rows) == 30 and sorted(rows.fit_seed.tolist()) == list(range(7, 37)) and rows.status.eq("ok").all()
            and rows.model.eq("mlp").all() and rows.feature_set.eq(feature).all(), "Invalid final MLP metric panel")
        require(rows.split_seed.eq(7).all() and rows.n_train.eq(850).all() and rows.n_val.eq(182).all() and rows.n_test.eq(183).all(), "MLP split metadata differs")
        for seed in range(7, 7 + n_seeds):
            row = rows.set_index("fit_seed").loc[seed]
            model_path, scaler_path = map(resolve_project_path, (row.model_path, row.scaler_path))
            require(model_path.name == f"mlp_model_seed_{seed}.keras" and scaler_path.name == f"mlp_scaler_seed_{seed}.pkl"
                and model_path.parent == scaler_path.parent and model_path.parent.name == feature, "Model/scaler seed or feature-set mismatch")
            request = {"model": "mlp", "feature_set": feature, "fit_seed": seed, "gradient": asdict(settings),
                "model_path": str(model_path), "scaler_path": str(scaler_path), "model_sha256": sha256(model_path), "scaler_sha256": sha256(scaler_path),
                "feature_names": list(split.X_test.columns), "test_global_positions": split.index_test.tolist(),
                "background_global_positions": tree_meta["background_global_positions"], "dataset_sha256": dataset_hash, "split_sha256": split_hash}
            tasks.append({"request": request, "params": params, "background": split.X_train.iloc[positions], "X_test": split.X_test,
                "y_test": split.y_test, "decision_threshold": float(row.decision_threshold),
                "test_metrics": {key: float(row[f"test_{key}"]) for key in ("auc_roc", "auc_pr", "f1_macro", "f1_high_risk")}})
    for name, indices in (("background_records.csv", tree_meta["background_global_positions"]), ("test_records.csv", tree_meta["test_global_positions"])):
        path = tree / name
        saved = pd.read_csv(path, float_precision="round_trip")
        expected = frame.iloc[indices][["Year", "Month", "Km", "Count"]].assign(row_position=indices)
        require(list(saved.columns) == list(expected.columns) and np.array_equal(saved.to_numpy(), expected.to_numpy()), "Saved tree record identities differ from the fixed split")
        source_hashes[str(path)] = sha256(path)
    versions = {name: version(name) for name in ("tensorflow", "keras", "shap", "numpy", "pandas", "scikit-learn")}
    run_request = {"versions": versions, "tree_manifest_sha256": sha256(tree / "analysis.json"), "source_sha256": source_hashes,
        "feature_sets": list(feature_sets), "fit_seeds": list(range(7, 7 + n_seeds)), "gradient": asdict(settings),
        "seed_requests": [task["request"] for task in tasks]}
    if output.exists() and any(output.iterdir()):
        require(resume and (output / "run_config.json").is_file(), "Output exists; use --resume with the same settings or a new directory")
        require(json.loads((output / "run_config.json").read_text()) == run_request, "Resume settings, assets or versions changed; use a new directory")
    else:
        create_empty_output_dir(output)
        save_json(output / "run_config.json", run_request)
    (output / "explanations").mkdir(exist_ok=True)
    for name in ("background_records.csv", "test_records.csv"):
        # Retain exactly the same identity tables as the validated tree analysis.
        (output / name).write_bytes((tree / name).read_bytes())
    for feature, X in raw_features.items():
        save_dataframe(output / "feature_values" / f"{feature}.csv", X)
    metadata = {"status": "partial", "versions": versions, "models": ["mlp"], "feature_sets": list(feature_sets),
        "fit_seeds": run_request["fit_seeds"], "gradient": asdict(settings), "positive_class": 1, "model_output": "probability",
        "explainer": "GradientExplainer", "method": "Expected Gradients", "workers": 1, "isolation": "one spawned process per model/seed",
        "source_sha256": {**source_hashes, str(get_dataset_path(data_dir)): dataset_hash, str(get_split_path(data_dir)): split_hash},
        **{key: tree_meta[key] for key in ("background_seed", "background_train_positions", "background_global_positions", "test_global_positions", "n_background", "n_test")},
        "interpretation": "Expected Gradients is sampled, unlike TreeExplainer. Probability units do not make numerical architecture differences pure variable-use effects. Seed SD is conditional on the fixed split/background, not generalization uncertainty."}
    save_json(output / "analysis.json", metadata)
    started = perf_counter()
    completed = []
    try:
        for index, task in enumerate(tasks, 1):
            request = task["request"]
            record = read_completed_seed(output, task)
            if record is None:
                try:
                    run_isolated_mlp_task(explain_mlp_seed, task, output)
                except BaseException as exc:
                    directory, _ = _seed_paths(output, request["feature_set"], request["fit_seed"])
                    save_json(directory / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
                    raise
                record = read_completed_seed(output, task)
                require(record is not None, "MLP child exited without committing its seed artifacts")
            completed.append(record)
            check = record[2]
            export_completed(output, tasks, completed)
            print(f"[{index}/{len(tasks)}] MLP/{request['feature_set']}/seed={request['fit_seed']} "
                f"{check['seconds']:.2f}s; MAE={check['mean_abs_reconstruction_error']:.6g}; "
                f"median={check['median_abs_reconstruction_error']:.6g}; P95={check['p95_abs_reconstruction_error']:.6g}; "
                f"max={check['max_additivity_error']:.6g}; quality={check['quality_status']}", flush=True)
    finally:
        checks, features, groups = export_completed(output, tasks)
        metadata.update(n_completed=len(checks), wall_seconds_this_invocation=perf_counter() - started)
        save_json(output / "analysis.json", metadata)
    require(len(checks) == len(tasks), "Partial MLP explanation panel")
    feature_summary = summarize(features, ["model", "feature_set", "feature", "group"], ["mean_abs_shap", "relative_importance", "rank"])
    feature_summary["aggregate_rank"] = feature_summary.groupby(["model", "feature_set"]).mean_abs_shap_mean.rank(ascending=False, method="min").astype(int)
    save_dataframe(output / "importance_summary.csv", feature_summary, float_format="%.17g")
    save_dataframe(output / "group_importance_summary.csv", summarize(groups, ["model", "feature_set", "group", "n_features"],
        ["sum_mean_abs_shap", "mean_abs_shap_per_feature", "relative_importance"]), float_format="%.17g")
    paired, comparisons = compare_rankings(features, models=("mlp",), feature_sets=feature_sets)
    save_dataframe(output / "feature_contrasts_by_seed.csv", paired, float_format="%.17g")
    save_dataframe(output / "feature_contrasts_summary.csv", comparisons, float_format="%.17g")
    require(all(sha256(path) == digest for path, digest in metadata["source_sha256"].items()), "Source data or final reports changed")
    require(all(sha256(task["request"][f"{asset}_path"]) == task["request"][f"{asset}_sha256"]
        for task in tasks for asset in ("model", "scaler")), "A saved MLP model/scaler changed during the run")
    bad = [check for check in checks if check["quality_status"] in ("exceeds_user_limit", "determinism_failed")]
    metadata["status"] = "quality_failed" if bad else "complete"
    metadata["quality_review_required"] = settings.max_reconstruction_p95 is None or any(check["inference_wrapper_max_difference"] != 0
        or check["n_reconstructed_outside_probability_range"] > 0 for check in checks)
    save_json(output / "analysis.json", metadata)
    require(not bad, "MLP quality/determinism checks failed; results retained. Review diagnostics and use a new directory with explicit sampling settings")
    if metadata["quality_review_required"]:
        warnings.warn("Review MLP MAE/median/P95/max reconstruction diagnostics before interpreting comparative figures; no default approximation threshold is imposed.", RuntimeWarning)
    return output
