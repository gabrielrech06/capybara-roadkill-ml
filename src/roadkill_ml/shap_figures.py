# render the final SHAP figure collection from cached explanations only.

import numpy as np
import pandas as pd
from .artifact_paths import create_empty_output_dir
from .config import resolve_project_path, get_feature_columns
from .final_shap import DEFAULT_OUTPUT, DEFAULT_REPORTS, FEATURE_SETS, GROUPS, _read_shap_panel, sha256, summarize
from .holdout_shap import _plot_beeswarm_on_axis
from .publication_style import FEATURE_LABELS, FEATURE_SET_LABELS, GROUP_LABELS, MODEL_COLORS, MODEL_LABELS, wrapped_configuration
from .validation import require


DEFAULT_FIGURES = f"{DEFAULT_REPORTS}/figuras_shap"


def render_shap_collection(tree_dir=DEFAULT_OUTPUT, mlp_dir=f"{DEFAULT_REPORTS}/mlp_shap", output_dir=DEFAULT_FIGURES, dpi=400):
    """15 seed-7 beeswarms, five 30-seed importance comparisons and group shares."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    tree, mlp, output = (resolve_project_path(path).resolve() for path in (tree_dir, mlp_dir, output_dir))
    require(dpi > 0 and all(not output.is_relative_to(source) and not source.is_relative_to(output)
        for source in (tree, mlp)), "Figures must use a separate output directory and positive dpi")
    tree_meta, tree_tables, hashes = _read_shap_panel(tree, ("rf", "xgb"))
    mlp_meta, mlp_tables, mlp_hashes = _read_shap_panel(mlp, ("mlp",))
    hashes.update(mlp_hashes)
    for key in ("background_global_positions", "test_global_positions"):
        require(tree_meta[key] == mlp_meta[key], "Tree/MLP record identities differ")
    features = pd.concat([tree_tables["importance_by_seed"], mlp_tables["importance_by_seed"]], ignore_index=True)
    groups = pd.concat([tree_tables["group_importance_by_seed"], mlp_tables["group_importance_by_seed"]], ignore_index=True)
    X_by_set = {}
    for feature_set in FEATURE_SETS:
        paths = [source / "feature_values" / f"{feature_set}.csv" for source in (tree, mlp)]
        left, right = [pd.read_csv(path, float_precision="round_trip") for path in paths]
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        require(left.row_position.tolist() == tree_meta["test_global_positions"], "Unexpected test record order")
        X_by_set[feature_set] = left.drop(columns="row_position")
        require(list(X_by_set[feature_set].columns) == get_feature_columns(feature_set), "Unexpected feature order")
        hashes.update({str(path): sha256(path) for path in paths})
    create_empty_output_dir(output)
    for model in MODEL_LABELS:
        (output / model).mkdir()
    comparison = output / "comparativos"
    comparison.mkdir()
    saved = []

    def save(fig, stem):
        for ax in fig.axes:
            for collection in ax.collections:
                collection.set_rasterized(False)
        for extension in ("png", "pdf"):
            path = stem.with_suffix(f".{extension}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            saved.append(path)
        plt.close(fig)

    with plt.rc_context({"font.size": 11, "pdf.fonttype": 42}):
        for feature_set in FEATURE_SETS:
            X = X_by_set[feature_set]
            summary = summarize(features.loc[features.feature_set.eq(feature_set)], ["model", "feature"], ["mean_abs_shap"])
            selected = {model: summary.loc[summary.model.eq(model)].sort_values(
                ["mean_abs_shap_mean", "feature"], ascending=[False, True]).head(15).feature.tolist() for model in MODEL_LABELS}
            values = {}
            for model in MODEL_LABELS:
                source = mlp if model == "mlp" else tree
                with np.load(source / "explanations" / f"{model}_{feature_set}_seed_7.npz", allow_pickle=False) as data:
                    values[model] = data["shap_values"].copy()
            maximum = max(float(np.abs(values[model][:, [X.columns.get_loc(f) for f in selected[model]]]).max())
                for model in MODEL_LABELS) * 1.05
            for model, name in MODEL_LABELS.items():
                fig, ax = plt.subplots(figsize=(8.4, 6.7))
                _plot_beeswarm_on_axis(ax, values[model], X, selected[model], 7, (-maximum, maximum), True)
                fig.text(.5, .975, name, ha="center", va="top", fontsize=15, fontweight="bold")
                fig.text(.5, .925, FEATURE_SET_LABELS[feature_set], ha="center", va="top", fontsize=12)
                fig.tight_layout(rect=(0., 0., 1., .88), pad=1.2)
                save(fig, output / model / f"beeswarm_{feature_set}")
            fig, axes = plt.subplots(1, 3, figsize=(23, 8), sharex=True)
            for ax, (model, name) in zip(axes, MODEL_LABELS.items()):
                block = summary.loc[summary.model.eq(model)].set_index("feature").loc[selected[model]]
                ax.barh(np.arange(15), block.mean_abs_shap_mean, xerr=block.mean_abs_shap_std, color=MODEL_COLORS[model], capsize=2)
                ax.set_yticks(np.arange(15), [FEATURE_LABELS[f] for f in selected[model]], fontsize=11)
                ax.invert_yaxis()
                ax.set_title(name, fontsize=15, fontweight="bold", pad=15)
                ax.set_xlabel("Mean |SHAP| for predicted HI probability", fontsize=11)
                ax.grid(axis="x", alpha=.12)
                ax.spines[["top", "right"]].set_visible(False)
            fig.suptitle(FEATURE_SET_LABELS[feature_set], fontsize=18, y=.98)
            fig.tight_layout(rect=(0, 0, 1, .92), pad=1.5, w_pad=3)
            save(fig, comparison / f"global_importance_{feature_set}")

        shares = summarize(groups, ["model", "feature_set", "group"], ["relative_importance"])
        fig, axes = plt.subplots(1, 3, figsize=(23, 6.5), sharey=True)
        for ax, (model, name) in zip(axes, MODEL_LABELS.items()):
            for index, (group, color) in enumerate(zip(GROUPS, ("#0072B2", "#D55E00", "#009E73"))):
                block = shares.loc[shares.model.eq(model) & shares.group.eq(group)].set_index("feature_set").loc[list(FEATURE_SETS)]
                ax.bar(np.arange(5) + (index - 1) * .23, block.relative_importance_mean, width=.22,
                    yerr=block.relative_importance_std, color=color, capsize=2, label=GROUP_LABELS[group])
            ax.set_xticks(np.arange(5), [wrapped_configuration(f) for f in FEATURE_SETS], fontsize=10)
            ax.set(title=name, ylim=(0, 1), ylabel="Relative importance")
            ax.title.set_fontsize(15)
            ax.title.set_fontweight("bold")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=.12)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .92), ncol=3,
            frameon=False)
        fig.suptitle("Relative importance of feature groups", fontsize=18, y=.99)
        fig.tight_layout(rect=(0, 0, 1, .80), pad=1.5)
        save(fig, comparison / "group_importance")
    require(all(sha256(path) == digest for path, digest in hashes.items()), "Cached SHAP inputs changed while rendering")
    return saved
