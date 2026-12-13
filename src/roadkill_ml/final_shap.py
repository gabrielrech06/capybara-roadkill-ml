# explain saved trees and combine cached final SHAP panels without refitting.

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import warnings
from .artifact_paths import create_empty_output_dir
from .config import BASE, RS500, RS1000, get_dataset_path, get_split_path, resolve_project_path
from .config import get_feature_columns
from .data import load_dataset, split_train_val_test
from .holdout_shap import deterministic_background_positions, load_internal_params, _strict_tree_explain, _plot_beeswarm_on_axis
from .metrics import classification_metrics
from .publication_style import FEATURE_LABELS, FEATURE_SET_LABELS, FIGURE_STYLE, GROUP_LABELS, MODEL_COLORS, MODEL_LABELS, wrapped_configuration
from .reporting import save_dataframe, save_json
from .shap_analysis import positive_class_probability
from .validation import require


MODELS = ("rf", "xgb")
FEATURE_SETS = ("BASE_KM", "BASE_RS500", "BASE_RS1000", "BASE_KM_RS500", "BASE_KM_RS1000")
DEFAULT_REPORTS = "models/experiments/final/reports"
DEFAULT_OUTPUT = f"{DEFAULT_REPORTS}/tree_shap"
ADDITIVITY_ATOL = 1e-5
GROUPS = ("BASE", "Km", "RS")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_group(feature):
    if feature == "Km":
        return "Km"
    if feature in RS500 or feature in RS1000:
        return "RS"
    if feature in BASE:
        return "BASE"
    raise ValueError(f"Unknown feature group: {feature}")


def importance_tables(values, columns, model, feature_set, seed):
    """sum feature mean absolute attributions within groups; retain group cardinality."""
    magnitudes = np.abs(values).mean(axis=0)
    total = float(magnitudes.sum())
    require(np.isfinite(values).all() and total > 0, "SHAP importances must be finite and nondegenerate")
    identity = {"model": model, "feature_set": feature_set, "fit_seed": seed}
    features = pd.DataFrame([{**identity, "feature": feature, "group": feature_group(feature),
        "mean_abs_shap": float(value), "relative_importance": float(value / total)} for feature, value in zip(columns, magnitudes)])
    features["rank"] = features.mean_abs_shap.rank(ascending=False, method="min").astype(int)
    groups = []
    for group in GROUPS:
        block = features.loc[features["group"].eq(group)]
        value = float(block.mean_abs_shap.sum())
        groups.append({**identity, "group": group, "n_features": len(block), "sum_mean_abs_shap": value,
            "mean_abs_shap_per_feature": value / len(block) if len(block) else 0., "relative_importance": value / total})
    return features, pd.DataFrame(groups)


def summarize(frame, keys, quantities):
    """describe the seed distribution with means and sample standard deviations."""
    return frame.groupby(keys, sort=False)[quantities].agg(["mean", "std"]).pipe(
        lambda result: result.set_axis([f"{column}_{stat}" for column, stat in result.columns], axis=1)).reset_index()


def compare_rankings(features, models=MODELS, feature_sets=FEATURE_SETS):
    """pair seeds and matching attributes across Km, scale and algorithm comparisons."""
    source = features.copy()
    source["feature_key"] = source.feature.str.replace("_500m", "", regex=False).str.replace("_1km", "", regex=False)
    comparisons = []
    for model in models:
        for reference, compared, factor in (("BASE_RS500", "BASE_KM_RS500", "Km"),
                ("BASE_RS1000", "BASE_KM_RS1000", "Km"), ("BASE_RS500", "BASE_RS1000", "scale"),
                ("BASE_KM_RS500", "BASE_KM_RS1000", "scale")):
            if reference in feature_sets and compared in feature_sets:
                comparisons.append((model, reference, model, compared, factor))
    comparisons.extend((left, feature, right, feature, "algorithm")
        for left, right in combinations(models, 2) for feature in feature_sets)
    rows = []
    for ref_model, reference, comp_model, compared, factor in comparisons:
        left = source.loc[source.model.eq(ref_model) & source.feature_set.eq(reference)]
        right = source.loc[source.model.eq(comp_model) & source.feature_set.eq(compared)]
        paired = left.merge(right, on=["fit_seed", "feature_key"], suffixes=("_reference", "_compared"), validate="one_to_one")
        # Adding Km compares shared predictors only; scale suffixes identify the same RS statistic.
        for item in paired.to_dict("records"):
            rows.append({"factor": factor, "reference_model": ref_model, "reference_feature_set": reference,
                "compared_model": comp_model, "compared_feature_set": compared, "feature_key": item["feature_key"],
                "group": item["group_reference"], "fit_seed": item["fit_seed"],
                "delta_mean_abs_shap": item["mean_abs_shap_compared"] - item["mean_abs_shap_reference"],
                "delta_relative_importance": item["relative_importance_compared"] - item["relative_importance_reference"],
                "rank_improvement": item["rank_reference"] - item["rank_compared"]})
    keys = ["factor", "reference_model", "reference_feature_set", "compared_model", "compared_feature_set", "feature_key", "group"]
    quantities = ["delta_mean_abs_shap", "delta_relative_importance", "rank_improvement"]
    paired = pd.DataFrame(rows, columns=[*keys, "fit_seed", *quantities])
    if paired.empty:
        return paired, pd.DataFrame(columns=[*keys, *(f"{q}_{stat}" for q in quantities for stat in ("mean", "std"))])
    return paired, summarize(paired, keys, quantities)


def validate_loaded_model(model, X, seed, params):
    """check model identity and exact feature order against its final configuration."""
    require(list(model.feature_names_in_) == list(X.columns) and model.n_features_in_ == X.shape[1], "Saved feature order differs from the centralized feature set")
    require(np.array_equal(model.classes_, [0, 1]), "Saved final models must expose LI=0 and HI=1 in that order")
    actual = model.get_params()
    require(actual["random_state"] == seed, "Saved model seed differs from the metric row")
    for key, expected in params.items():
        if key not in {"imbalance_strategy", "balance_strategy"}:
            require(actual.get(key) == expected, f"Saved hyperparameter differs: {key}")


def render_figures(features, groups, output, X_test, n_seeds, dpi, models=MODELS, explanation_dirs=None, *, png_filenames=None, individual_panels=False):
    """render aggregate bars, fixed-seed beeswarms, and optional group shares."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figures = output if png_filenames else output / "figures"
    figures.mkdir(exist_ok=True)
    seed_context = "fixed seed 7" if n_seeds == 1 else "30 training seeds; mean ± SD"
    explanation_dirs = explanation_dirs or {model: output for model in models}
    selected_set = "BASE_KM_RS500"
    summary = summarize(features.loc[features.feature_set.eq(selected_set)], ["model", "feature"], ["mean_abs_shap"])
    selected_by_model = {model: summary.loc[summary.model.eq(model)].sort_values(["mean_abs_shap_mean", "feature"], ascending=[False, True]).head(15).feature.tolist() for model in models}

    def make_vector(fig):
        for ax in fig.axes:
            for collection in ax.collections:
                collection.set_rasterized(False)

    def save(fig, name):
        if png_filenames:
            fig.savefig(figures / png_filenames[name], dpi=dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            return
        make_vector(fig)
        for extension in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{extension}", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def draw_global(ax, model):
        selected = selected_by_model[model]
        block = summary.loc[summary.model.eq(model)].set_index("feature").loc[selected]
        ax.barh(np.arange(len(selected)), block.mean_abs_shap_mean, xerr=block.mean_abs_shap_std.fillna(0),
            color=MODEL_COLORS[model], capsize=2)
        ax.set_yticks(np.arange(len(selected)), [FEATURE_LABELS[name] for name in selected])
        ax.set(title=MODEL_LABELS[model], xlabel="Mean absolute SHAP for P(HI)")
        ax.grid(axis="x", alpha=.15)
        ax.invert_yaxis()

    def draw_beeswarm(ax, model):
        _plot_beeswarm_on_axis(ax, illustrative[model], X_test[selected_set], selected_by_model[model], 7, (-maximum, maximum), color_bar=True)
        for collection in ax.collections:
            collection.set_rasterized(False)

    def save_individual(fig, ax, model, kind):
        stem = f"shap_{kind}_{model}_500m"
        ax.set_title(MODEL_LABELS[model], fontsize=12)
        ax.tick_params(axis="both", labelsize=9)
        fig.subplots_adjust(left=.24, right=.90, bottom=.12, top=.93)
        make_vector(fig)
        fig.savefig(figures / f"{stem}.png", dpi=dpi)
        fig.savefig(figures / f"{stem}.pdf")
        plt.close(fig)

    with plt.rc_context({**FIGURE_STYLE, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, len(models), figsize=(7.4 * len(models), 7), sharex=True, squeeze=False)
        axes = axes[0]
        for ax, model in zip(axes, models):
            draw_global(ax, model)
        global_xlim = axes[0].get_xlim()
        fig.suptitle(f"Global SHAP importance ({seed_context})")
        fig.text(.5, .935, FEATURE_SET_LABELS[selected_set], ha="center")
        fig.tight_layout(rect=(0, 0, 1, .91))
        save(fig, "global_importance")

        illustrative = {}
        for model in models:
            with np.load(explanation_dirs[model] / "explanations" / f"{model}_{selected_set}_seed_7.npz", allow_pickle=False) as data:
                illustrative[model] = data["shap_values"].copy()
        maximum = max(float(np.abs(values[:, [X_test[selected_set].columns.get_loc(f) for f in selected_by_model[model]]]).max())
            for model, values in illustrative.items()) * 1.05
        fig, axes = plt.subplots(1, len(models), figsize=(7.4 * len(models), 7), squeeze=False)
        for ax, model in zip(axes[0], models):
            draw_beeswarm(ax, model)
            method = "Expected Gradients" if model == "mlp" else "TreeExplainer"
            ax.set_title(f"{MODEL_LABELS[model]} — {method}")
        fig.suptitle("SHAP contributions to P(HI), seed 7")
        fig.text(.5, .935, FEATURE_SET_LABELS[selected_set], ha="center")
        fig.tight_layout(rect=(0, 0, 1, .91))
        save(fig, "beeswarm_seed7")

        if individual_panels:
            with plt.rc_context({"axes.labelsize": 10}):
                for model in models:
                    fig, ax = plt.subplots(figsize=(5.2, 4.65))
                    draw_global(ax, model)
                    ax.set_xlim(*global_xlim)
                    save_individual(fig, ax, model, "global")

                    fig, ax = plt.subplots(figsize=(5.2, 4.65))
                    draw_beeswarm(ax, model)
                    save_individual(fig, ax, model, "beeswarm")

        if groups is None:
            return

        shares = summarize(groups, ["model", "feature_set", "group"], ["relative_importance"])
        fig, axes = plt.subplots(1, len(models), figsize=(7.4 * len(models), 6.5), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, model in zip(axes, models):
            for index, (group, color) in enumerate(zip(GROUPS, ("#0072B2", "#D55E00", "#009E73"))):
                block = shares.loc[shares.model.eq(model) & shares.group.eq(group)].set_index("feature_set").loc[list(FEATURE_SETS)]
                ax.bar(np.arange(5) + (index - 1) * .23, block.relative_importance_mean, width=.22,
                    yerr=block.relative_importance_std.fillna(0), color=color, capsize=2, label=GROUP_LABELS[group])
            ax.set_xticks(np.arange(5), [wrapped_configuration(f) for f in FEATURE_SETS], fontsize=9)
            ax.set(title=MODEL_LABELS[model], ylim=(0, 1), ylabel="Share of mean absolute SHAP")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=.15)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93), ncol=3,
            fontsize=10, frameon=False)
        fig.suptitle(f"HI probability: relative group attributions ({seed_context})")
        fig.tight_layout(rect=(0, 0, 1, .82))
        save(fig, "group_importance")


def explain_saved_run(task):
    """explain one saved model; this worker never trains or updates model artifacts."""
    feature, split, name, seed, params, row, positions, output = task
    start = perf_counter()
    model_path = resolve_project_path(row.model_path)
    digest = sha256(model_path)
    model = joblib.load(model_path)
    validate_loaded_model(model, split.X_test, seed, params)
    # bound inference threads when several independent explanations run together.
    model.n_jobs = 1
    predictions = positive_class_probability(model, split.X_test)
    actual = classification_metrics(split.y_test, predictions, float(row.decision_threshold))
    errors = {metric: abs(actual[metric] - float(row[f"test_{metric}"])) for metric in ("auc_roc", "auc_pr", "f1_macro", "f1_high_risk")}
    require(all(np.isfinite(value) and value < 1e-12 for value in errors.values()), f"Loaded predictions do not reproduce saved test metrics: {name}/{feature}/{seed}: {errors}")
    values, base, error, method = _strict_tree_explain(model, split.X_train.iloc[positions], split.X_test, predictions)
    require(error <= ADDITIVITY_ATOL, f"Probability additivity exceeds {ADDITIVITY_ATOL}: {error}")
    require(sha256(model_path) == digest, "Saved model bytes changed during explanation")
    np.savez_compressed(output / "explanations" / f"{name}_{feature}_seed_{seed}.npz", shap_values=values,
        base_value=base, probability_hi=predictions, test_row_positions=split.index_test,
        feature_names=np.asarray(split.X_test.columns, dtype=str))
    features, groups = importance_tables(values, split.X_test.columns, name, feature, seed)
    validation = {"model": name, "feature_set": feature, "fit_seed": seed, "model_path": str(model_path),
        "model_sha256": digest, "n_background": len(positions), "n_test": len(predictions), "n_features": values.shape[1],
        "positive_class": 1, "class_index": 1, "base_value": base, "max_additivity_error": error,
        "max_saved_metric_error": max(errors.values()), "seconds": perf_counter() - start, "explainer": method,
        "model_output": "probability", "feature_perturbation": "interventional"}
    return features, groups, validation


def run_final_shap(output_dir=DEFAULT_OUTPUT, reports_dir=DEFAULT_REPORTS, data_dir="data", n_seeds=30, dpi=400, workers=1):
    """load and explain ten final configurations, checking every seed before export."""
    require(n_seeds in (1, 30), "Use one fixed seed (7) for the pilot or all 30 seeds (7-36)")
    require(workers >= 1, "workers must be >= 1")
    started = perf_counter()
    output, reports = resolve_project_path(output_dir), resolve_project_path(reports_dir)
    frame = load_dataset(get_dataset_path(data_dir))
    data_hashes = {str(path): sha256(path) for path in (get_dataset_path(data_dir), get_split_path(data_dir))}
    splits = {feature: split_train_val_test(frame, feature, split_path=get_split_path(data_dir)) for feature in FEATURE_SETS}
    positions = deterministic_background_positions(850, 100, 7)
    first = splits[FEATURE_SETS[0]]
    require((len(first.X_train), len(first.X_val), len(first.X_test)) == (850, 182, 183), "Unexpected fixed split sizes")
    source_tables, parameters = {}, {}
    for feature, split in splits.items():
        require(np.array_equal(split.index_test, first.index_test) and np.array_equal(split.index_train, first.index_train), "Feature sets must use identical ordered records")
        for model in MODELS:
            parameters[model, feature] = load_internal_params(feature, model, reports)
            config_path = reports / "holdout_evaluation" / feature / model / "config.json"
            path = config_path.with_name("metrics_by_seed.csv")
            data_hashes[str(path)] = sha256(path)
            data_hashes[str(config_path)] = sha256(config_path)
            metrics = pd.read_csv(path, float_precision="round_trip")
            require(len(metrics) == 30 and sorted(metrics.fit_seed.tolist()) == list(range(7, 37)) and metrics.status.eq("ok").all(), f"Incomplete final metrics: {model}/{feature}")
            require(metrics.model.eq(model).all() and metrics.feature_set.eq(feature).all() and metrics.split_seed.eq(7).all(), "Metric identity differs from requested final model")
            require(metrics.n_train.eq(850).all() and metrics.n_val.eq(182).all() and metrics.n_test.eq(183).all(), "Metric split sizes differ")
            source_tables[model, feature] = metrics.set_index("fit_seed")
    create_empty_output_dir(output)
    (output / "explanations").mkdir()
    save_dataframe(output / "background_records.csv", frame.iloc[first.index_train[positions]][["Year", "Month", "Km", "Count"]].assign(row_position=first.index_train[positions]))
    save_dataframe(output / "test_records.csv", frame.iloc[first.index_test][["Year", "Month", "Km", "Count"]].assign(row_position=first.index_test))
    features, groups, validation = [], [], []
    tasks = []
    for feature, split in splits.items():
        save_dataframe(output / "feature_values" / f"{feature}.csv", split.X_test.assign(row_position=split.index_test))
        for name in MODELS:
            for seed in range(7, 7 + n_seeds):
                tasks.append((feature, split, name, seed, parameters[name, feature], source_tables[name, feature].loc[seed], positions, output))
    context = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) if workers > 1 else nullcontext(None)
    with context as pool:
        results = pool.map(explain_saved_run, tasks) if pool is not None else map(explain_saved_run, tasks)
        for feature_rows, group_rows, check in results:
            features.append(feature_rows)
            groups.append(group_rows)
            validation.append(check)
            save_dataframe(output / "validation_by_seed.csv", pd.DataFrame(validation), float_format="%.17g")
            save_dataframe(output / "importance_by_seed.csv", pd.concat(features, ignore_index=True), float_format="%.17g")
            print(f"[{len(validation)}/{10 * n_seeds}] {check['model']}/{check['feature_set']}/seed={check['fit_seed']}: "
                f"{check['seconds']:.2f}s; additivity={check['max_additivity_error']:.3g}", flush=True)
    features, groups = pd.concat(features, ignore_index=True), pd.concat(groups, ignore_index=True)
    save_dataframe(output / "group_importance_by_seed.csv", groups, float_format="%.17g")
    feature_summary = summarize(features, ["model", "feature_set", "feature", "group"], ["mean_abs_shap", "relative_importance", "rank"])
    feature_summary["aggregate_rank"] = feature_summary.groupby(["model", "feature_set"]).mean_abs_shap_mean.rank(ascending=False, method="min").astype(int)
    save_dataframe(output / "importance_summary.csv", feature_summary, float_format="%.17g")
    save_dataframe(output / "group_importance_summary.csv", summarize(groups, ["model", "feature_set", "group", "n_features"],
        ["sum_mean_abs_shap", "mean_abs_shap_per_feature", "relative_importance"]), float_format="%.17g")
    paired, comparisons = compare_rankings(features)
    save_dataframe(output / "feature_contrasts_by_seed.csv", paired, float_format="%.17g")
    save_dataframe(output / "feature_contrasts_summary.csv", comparisons, float_format="%.17g")
    render_figures(features, groups, output, {f: split.X_test for f, split in splits.items()}, n_seeds, dpi)
    require(all(sha256(path) == digest for path, digest in data_hashes.items()), "Input data, split or training reports changed")
    save_json(output / "analysis.json", {"versions": {name: version(name) for name in ("shap", "numpy", "pandas", "scikit-learn", "xgboost", "matplotlib")},
        "source_sha256": data_hashes, "models": list(MODELS), "feature_sets": list(FEATURE_SETS), "fit_seeds": list(range(7, 7 + n_seeds)),
        "workers": workers, "wall_seconds": perf_counter() - started,
        "background_seed": 7, "background_train_positions": positions.tolist(), "background_global_positions": first.index_train[positions].tolist(),
        "test_global_positions": first.index_test.tolist(), "n_background": 100, "n_test": 183, "positive_class": 1,
        "explainer": "TreeExplainer", "model_output": "probability", "feature_perturbation": "interventional", "explainer_input_dtype": "float32", "additivity_atol": ADDITIVITY_ATOL,
        "rf_threshold_encoding": "routing-equivalent integer feature ranks and half-integer thresholds; all original background/test feature values checked against every split; no fitted-model modification",
        "illustrative_beeswarm_seed": 7, "group_definition": "sum of feature mean(abs(SHAP)); relative share within each model/seed; not a joint-coalition Shapley value",
        "group_sizes": {"BASE": 21, "Km": 1, "RS": 8}, "seed_dispersion": "sample SD; conditional on fixed split and fixed training-only background; not generalization uncertainty",
        "prediction_validation": "four saved test metrics at the original validation threshold; original per-record probabilities were not persisted by final training",
        "interpretation": "No causal or direct ecological relevance claim. Correlated predictors and interventional background affect attribution allocation. Group totals depend on feature counts; per-feature averages are also exported.",
        "tuning": "Hyperparameters selected on mean CV AUC-ROC of BASE_KM_RS500 and BASE_KM_RS1000, then reused for all feature sets."})
    return output


def _read_shap_panel(directory, models):
    """read a full cached panel without loading models or invoking an explainer."""
    metadata = json.loads((directory / "analysis.json").read_text())
    require(set(metadata["models"]) == set(models) and set(metadata["feature_sets"]) == set(FEATURE_SETS)
        and metadata["fit_seeds"] == list(range(7, 37)) and metadata["positive_class"] == 1
        and metadata["model_output"] == "probability", f"Not a complete final probability panel: {directory}")
    if "mlp" in models:
        require(metadata.get("status") == "complete", "MLP explanations are partial or failed an explicit quality/determinism check")
        require(metadata["explainer"] == "GradientExplainer" and metadata["method"] == "Expected Gradients", "Unexpected MLP explanation method")
    else:
        require(metadata["explainer"] == "TreeExplainer" and metadata["feature_perturbation"] == "interventional", "Unexpected tree explanation method")
    tables = {}
    hashes = {str(directory / "analysis.json"): sha256(directory / "analysis.json")}
    for name in ("importance_by_seed", "group_importance_by_seed", "validation_by_seed", "importance_summary", "group_importance_summary"):
        path = directory / f"{name}.csv"
        tables[name] = pd.read_csv(path, float_precision="round_trip")
        hashes[str(path)] = sha256(path)
    features, groups, checks = (tables[name] for name in ("importance_by_seed", "group_importance_by_seed", "validation_by_seed"))
    expected = {(model, feature, seed) for model in models for feature in FEATURE_SETS for seed in range(7, 37)}
    identity = ["model", "feature_set", "fit_seed"]
    require(not checks.duplicated(identity).any() and set(checks[identity].itertuples(index=False, name=None)) == expected,
        f"Missing or duplicate cached seeds: {directory}")
    require(set(features[identity].itertuples(index=False, name=None)) == expected
        and set(groups[identity].itertuples(index=False, name=None)) == expected, "Cached importance panel identity mismatch")
    require(not features.duplicated([*identity, "feature"]).any() and not groups.duplicated([*identity, "group"]).any(), "Duplicate cached attributes/groups")
    require(checks.n_test.eq(183).all() and checks.n_background.eq(100).all() and checks.positive_class.eq(1).all()
        and checks.model_output.eq("probability").all(), "Cached prediction/explanation protocol mismatch")
    if "mlp" in models:
        require(checks.explainer.eq("GradientExplainer").all() and all(checks[key].eq(metadata["gradient"][key]).all()
            for key in ("nsamples", "rseed", "batch_size")), "Mixed MLP explainer/sampling configurations")
    for model, feature, seed in sorted(expected):
        columns = get_feature_columns(feature)
        block = features.loc[features.model.eq(model) & features.feature_set.eq(feature) & features.fit_seed.eq(seed)]
        group_block = groups.loc[groups.model.eq(model) & groups.feature_set.eq(feature) & groups.fit_seed.eq(seed)]
        require(block.feature.tolist() == columns and set(group_block.group) == set(GROUPS), "Cached feature order or groups mismatch")
        path = directory / "explanations" / f"{model}_{feature}_seed_{seed}.npz"
        with np.load(path, allow_pickle=False) as data:
            values, probabilities = data["shap_values"], data["probability_hi"]
            require(values.shape == (183, len(columns)) and np.isfinite(values).all()
                and data["feature_names"].tolist() == columns and data["test_row_positions"].tolist() == metadata["test_global_positions"],
                f"Explanation/attribute/record mismatch: {path}")
            require(probabilities.shape == (183,) and np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
                and np.isfinite(data["base_value"]).all(), f"Invalid cached HI probabilities: {path}")
            require(np.allclose(block.mean_abs_shap, np.abs(values).mean(axis=0), atol=1e-14, rtol=0), "Cached importance differs from its SHAP matrix")
        require(np.isfinite(group_block[["sum_mean_abs_shap", "relative_importance"]].to_numpy()).all()
            and np.isclose(group_block.relative_importance.sum(), 1), "Invalid group importance shares")
        if model == "mlp":
            marker = directory / "runs" / feature / f"seed_{seed}" / "complete.json"
            saved = json.loads(marker.read_text())
            require(saved["request"]["gradient"] == metadata["gradient"] and saved["request"]["feature_set"] == feature
                and saved["request"]["fit_seed"] == seed and saved["sha256"]["explanation"] == sha256(path), f"Changed MLP explanation: {path}")
            hashes[str(marker)] = sha256(marker)
        hashes[str(path)] = sha256(path)
    return metadata, tables, hashes


def combine_final_shap(tree_dir=DEFAULT_OUTPUT, mlp_dir=f"{DEFAULT_REPORTS}/mlp_shap",
        output_dir=f"{DEFAULT_REPORTS}/shap_comparison", dpi=400):
    """export three-model tables/figures from cached explanations only, to a new directory."""
    tree, mlp, output = (resolve_project_path(path).resolve() for path in (tree_dir, mlp_dir, output_dir))
    require(all(not output.is_relative_to(source) and not source.is_relative_to(output) for source in (tree, mlp)),
        "Comparative outputs must be separate from both original analyses")
    tree_meta, tree_tables, hashes = _read_shap_panel(tree, MODELS)
    mlp_meta, mlp_tables, mlp_hashes = _read_shap_panel(mlp, ("mlp",))
    hashes.update(mlp_hashes)
    for key in ("background_seed", "background_train_positions", "background_global_positions", "test_global_positions", "n_background", "n_test"):
        require(tree_meta[key] == mlp_meta[key], f"Tree/MLP background or test identity differs: {key}")
    for name in ("DataCapybaraMain.csv", "split_70_15_15_seed7.json"):
        left = [value for path, value in tree_meta["source_sha256"].items() if Path(path).name == name]
        right = [value for path, value in mlp_meta["source_sha256"].items() if Path(path).name == name]
        require(len(left) == 1 and left == right, f"Tree/MLP source differs: {name}")
    copies, X_test = {}, {}
    for name in ("background_records.csv", "test_records.csv", *(f"feature_values/{feature}.csv" for feature in FEATURE_SETS)):
        left, right = tree / name, mlp / name
        a, b = (pd.read_csv(path, float_precision="round_trip") for path in (left, right))
        require(list(a.columns) == list(b.columns) and np.array_equal(a.to_numpy(), b.to_numpy()), f"Raw values/record order differ: {name}")
        copies[name] = left.read_bytes()
        hashes[str(left)], hashes[str(right)] = sha256(left), sha256(right)
        if name.startswith("feature_values/"):
            feature = Path(name).stem
            require(a.row_position.tolist() == tree_meta["test_global_positions"], "Unexpected saved test row order")
            X_test[feature] = a.drop(columns="row_position")
            require(list(X_test[feature].columns) == get_feature_columns(feature), "Raw display attributes differ from centralized feature definitions")
    create_empty_output_dir(output)
    combined = {}
    for name in tree_tables:
        # preserve the saved tree feature/group means, SDs and ranks verbatim as numbers.
        combined[name] = pd.concat([tree_tables[name], mlp_tables[name]], ignore_index=True)
        save_dataframe(output / f"{name}.csv", combined[name], float_format="%.17g")
    for name, raw in copies.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    models = (*MODELS, "mlp")
    paired, summary = compare_rankings(combined["importance_by_seed"], models=models)
    save_dataframe(output / "feature_contrasts_by_seed.csv", paired, float_format="%.17g")
    save_dataframe(output / "feature_contrasts_summary.csv", summary, float_format="%.17g")
    render_figures(combined["importance_by_seed"], combined["group_importance_by_seed"], output, X_test, 30, dpi,
        models=models, explanation_dirs={"rf": tree, "xgb": tree, "mlp": mlp})
    require(all(sha256(path) == digest for path, digest in hashes.items()), "Cached source explanations changed during comparative export")
    save_json(output / "analysis.json", {"models": list(models), "feature_sets": list(FEATURE_SETS), "fit_seeds": list(range(7, 37)),
        "source_sha256": hashes, "explanation_directories": {"rf": str(tree), "xgb": str(tree), "mlp": str(mlp)},
        "methods": {"rf": "interventional TreeExplainer", "xgb": "interventional TreeExplainer", "mlp": "GradientExplainer / Expected Gradients"},
        "model_output": "probability", "positive_class": 1, "illustrative_beeswarm_seed": 7,
        "gradient_settings": mlp_meta["gradient"], "gradient_quality_review_required": mlp_meta.get("quality_review_required", True),
        "interpretation": "All outputs explain P(HI=1), but method assumptions and sampling errors differ. Architecture contrasts are not pure variable-use effects or causal effects. Seed SD is conditional on the shared data/background and includes approximate attribution error for MLP."})
    if mlp_meta.get("quality_review_required", True):
        warnings.warn("Comparative figures include sampled Expected Gradients; review MLP reconstruction diagnostics before publication.", RuntimeWarning)
    return output
