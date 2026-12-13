# compare final feature sets using seed-paired test metrics on the fixed holdout.

from __future__ import annotations
import hashlib
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from .artifact_paths import create_empty_output_dir
from .config import PROJECT_ROOT, VALID_FEATURE_SETS, resolve_project_path
from .publication_style import FEATURE_SET_LABELS, FIGURE_STYLE, LOCATION, METRIC_LABELS, MODEL_COLORS, MODEL_LABELS, OFFSET_LABELS
from .reporting import save_dataframe, save_json
from .validation import require


MODELS = ("rf", "xgb", "mlp")
SEEDS = tuple(range(7, 37))
METRICS = ("test_auc_roc", "test_f1_macro")
CONTRASTS = (
    ("BASE", "BASE_KM"),
    ("BASE", "BASE_RS500"),
    ("BASE", "BASE_RS1000"),
    ("BASE_KM", "BASE_KM_RS500"),
    ("BASE_KM", "BASE_KM_RS1000"),
    ("BASE_RS500", "BASE_RS1000"),
    ("BASE_KM_RS500", "BASE_KM_RS1000"),
    ("BASE_RS500", "BASE_KM_RS500"),
    ("BASE_RS1000", "BASE_KM_RS1000"),
)
DEFAULT_INPUT_DIR = PROJECT_ROOT / "models/experiments/final/reports/holdout_evaluation"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR.parent / "paired_contrasts"
HEATMAP_GROUPS = (
    ("Addition of Road Location", (CONTRASTS[0], CONTRASTS[7], CONTRASTS[8]),
     ("Without RS", "With RS (500 m)", "With RS (1,000 m)")),
    ("Addition of Remote Sensing", CONTRASTS[1:5],
     ("Without Km (500 m)", "Without Km (1,000 m)", "With Km (500 m)", "With Km (1,000 m)")),
    ("Scale comparison (1,000 m − 500 m)", CONTRASTS[5:7], ("Without Km", "With Km")),
)
HEATMAP_LIMIT = 0.065


def load_final_metrics(input_dir: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """validate all 18 final CSVs and retain only identity and the two test metrics."""
    expected = {input_dir / feature / model / "metrics_by_seed.csv" for model in MODELS for feature in VALID_FEATURE_SETS}
    actual = set(input_dir.rglob("metrics_by_seed.csv"))
    require(actual == expected,f"Expected exactly 18 configurations. Missing: {sorted(map(str, expected - actual))}. unexpected: {sorted(map(str, actual - expected))}")

    frames, sources = [], {}
    for model in MODELS:
        for feature in VALID_FEATURE_SETS:
            path = input_dir / feature / model / "metrics_by_seed.csv"
            raw = path.read_bytes()
            frame = pd.read_csv(BytesIO(raw), float_precision="round_trip")
            label = f"{model}/{feature}"
            required = {"status", "model", "feature_set", "fit_seed", "split_seed", "period", "n_rows", "n_train", "n_val", "n_test", *METRICS}

            require(required <= set(frame.columns), f"{label}: missing columns {sorted(required - set(frame.columns))}")
            require(len(frame) == 30, f"{label}: expected 30 seeds, received {len(frame)}")
            require(frame["model"].eq(model).all() and frame["feature_set"].eq(feature).all(), f"{label}: model or feature-set identity mismatch")
            require(frame["status"].eq("ok").all(), f"{label}: every status must be ok")

            seeds = pd.to_numeric(frame["fit_seed"], errors="raise")
            require(not seeds.duplicated().any() and sorted(seeds.tolist()) == list(SEEDS), f"{label}: missing, duplicate or invalid seeds, expected 7-36")

            frame["fit_seed"] = seeds.astype(int)
            for column, value in (("split_seed", 7), ("n_rows", 1215), ("n_train", 850), ("n_val", 182), ("n_test", 183)):
                require(pd.to_numeric(frame[column], errors="raise").eq(value).all(), f"{label}: inconsistent fixed split metadata in {column}")
            require(frame["period"].eq("full_period").all(), f"{label}: expected full_period")

            for metric in METRICS:
                values = pd.to_numeric(frame[metric], errors="raise").to_numpy(dtype=float)
                require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), f"{label}: invalid {metric}")
                frame[metric] = values

            frames.append(frame[["model", "feature_set", "fit_seed", *METRICS]])
            sources[str(path.relative_to(input_dir))] = hashlib.sha256(raw).hexdigest()

    return pd.concat(frames, ignore_index=True), sources


def calculate_contrasts(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """join configurations by seed and summarize the 30 signed differences."""
    individual = []

    for model in MODELS:
        block = metrics.loc[metrics["model"].eq(model)]

        for reference, compared in CONTRASTS:
            left = block.loc[block["feature_set"].eq(reference), ["fit_seed", *METRICS]]
            right = block.loc[block["feature_set"].eq(compared), ["fit_seed", *METRICS]]
            paired = left.merge(right, on="fit_seed", how="outer", validate="one_to_one", suffixes=("_reference", "_compared"), indicator=True).sort_values("fit_seed")
            require(paired["_merge"].eq("both").all() and paired["fit_seed"].tolist() == list(SEEDS), f"{model}: {compared} - {reference} requires all 30 matched seeds")

            for metric in METRICS:
                for row in paired.to_dict("records"):
                    ref, comp = float(row[f"{metric}_reference"]), float(row[f"{metric}_compared"])

                    individual.append({"model": model, "contrast": f"{compared} - {reference}",
                        "reference_feature_set": reference, "compared_feature_set": compared,
                        "metric": metric, "fit_seed": int(row["fit_seed"]),
                        "reference_value": ref, "compared_value": comp, "difference": comp - ref})

    individual = pd.DataFrame(individual)
    summaries = []
    keys = ["model", "contrast", "reference_feature_set", "compared_feature_set", "metric"]

    for identity, block in individual.groupby(keys, sort=False):
        values = block["difference"].to_numpy()
        summaries.append({**dict(zip(keys, identity)), "n_seeds": len(values),
            "mean_difference": float(values.mean()), "sd_difference": float(values.std(ddof=1)),
            "median_difference": float(np.median(values)), "min_difference": float(values.min()),
            "max_difference": float(values.max()), "n_positive": int((values > 0).sum()),
            "n_negative": int((values < 0).sum()), "n_zero": int((values == 0).sum())})

    return individual, pd.DataFrame(summaries)


def plot_contrasts(individual: pd.DataFrame, summary: pd.DataFrame, output_dir: Path, dpi: int, *, filenames=None, include_scale: bool = True) -> None:
    """save two signed heatmaps and optionally a scale comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = filenames or {"test_auc_roc": "heatmap_test_auc_roc.png", "test_f1_macro": "heatmap_test_f1_macro.png", "scale": "scale_comparison.png"}
    with plt.rc_context(FIGURE_STYLE):
        for metric in METRICS:
            values = summary.loc[summary["metric"].eq(metric)].pivot(index="contrast", columns="model", values="mean_difference")[list(MODELS)]
            fig = plt.figure(figsize=(10.5, 8))
            grid = fig.add_gridspec(3, 2, width_ratios=(1, .04), height_ratios=(3, 4, 2), hspace=.35, wspace=.08)
            colorbar_ax = fig.add_subplot(grid[:, 1])
            for index, (question, contrasts, labels) in enumerate(HEATMAP_GROUPS):
                ax = fig.add_subplot(grid[index, 0])
                order = [f"{compared} - {reference}" for reference, compared in contrasts]
                sns.heatmap(values.loc[order].rename(columns=MODEL_LABELS), ax=ax, annot=True, fmt="+.3f",
                    yticklabels=labels, cmap="RdBu", center=0, vmin=-HEATMAP_LIMIT, vmax=HEATMAP_LIMIT, linewidths=.6,
                    cbar=index == 0, cbar_ax=colorbar_ax if index == 0 else None,
                    cbar_kws={"label": f"Mean paired Δ {METRIC_LABELS[metric]}",
                              "ticks": [-HEATMAP_LIMIT, -.04, -.02, 0, .02, .04, HEATMAP_LIMIT],
                              "format": "%.3f"})

                ax.set(xlabel="Algorithm" if index == 2 else "", ylabel="")
                ax.set_title(question, loc="left", fontsize=11, pad=7)

                ax.set_yticklabels(labels, rotation=0, ha="right", va="center", fontsize=10)
                ax.tick_params(axis="y", length=0, pad=10)
                ax.tick_params(axis="x", bottom=index == 2, labelbottom=index == 2)

            fig.suptitle(f"Paired {METRIC_LABELS[metric]} differences", y=.98)
            fig.subplots_adjust(left=.19, right=.89, top=.89, bottom=.09)
            fig.savefig(output_dir / filenames[metric], dpi=dpi, bbox_inches="tight")
            plt.close(fig)

        if not include_scale:
            return

        fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), sharex=True)
        for row, metric in enumerate(METRICS):
            for column, (reference, names) in enumerate((
                ("BASE", ("BASE_RS500", "BASE_RS1000")),
                ("BASE_KM", ("BASE_KM_RS500", "BASE_KM_RS1000")),
            )):
                ax = axes[row, column]
                for index, model in enumerate(MODELS):
                    color = MODEL_COLORS[model]
                    x = np.arange(2) + (index - 1) * .16
                    means, deviations = [], []

                    for scale, compared in enumerate(names):
                        label = f"{compared} - {reference}"
                        block = individual.loc[individual["model"].eq(model) & individual["metric"].eq(metric) & individual["contrast"].eq(label)].sort_values("fit_seed")
                        values = block["difference"].to_numpy()
                        ax.scatter(x[scale] + np.linspace(-.035, .035, len(values)), values, s=10, alpha=.22, color=color, zorder=2)
                        means.append(values.mean())
                        deviations.append(values.std(ddof=1))

                    ax.errorbar(x, means, yerr=deviations, color=color, marker="o", capsize=4, linewidth=1.5, label=MODEL_LABELS[model], zorder=3)
     
                ax.axhline(0, color="0.4", linewidth=.8, linestyle="--")
                ax.set_xticks([0, 1], list(OFFSET_LABELS.values()))
                ax.tick_params(axis="x", labelbottom=True)
                ax.set(xlim=(-.4, 1.4), ylabel=f"Δ {METRIC_LABELS[metric]}")
                if row == 0:
                    ax.set_title(f"{'With' if column else 'Without'} {LOCATION}\n"
                                 f"Relative to {FEATURE_SET_LABELS[reference]}")
                ax.grid(axis="y", alpha=.2)

        for row in axes:
            limits = [ax.get_ylim() for ax in row]
            for ax in row:
                ax.set_ylim(min(pair[0] for pair in limits), max(pair[1] for pair in limits))

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, .94))
        fig.suptitle("Remote Sensing additions at 500 m and 1,000 m", y=.98)
        fig.tight_layout(rect=(0, 0, 1, .89))
        fig.savefig(output_dir / filenames["scale"], dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def run_analysis(input_dir=DEFAULT_INPUT_DIR, output_dir=DEFAULT_OUTPUT_DIR, dpi: int = 400) -> Path:
    """validate inputs before writing new reports and verify source bytes afterward."""
    input_dir, output_dir = resolve_project_path(input_dir), resolve_project_path(output_dir)
    require(not output_dir.resolve().is_relative_to(input_dir.resolve()), "Output must be outside the input directory")

    metrics, sources = load_final_metrics(input_dir)
    individual, summary = calculate_contrasts(metrics)
    create_empty_output_dir(output_dir)
    save_dataframe(output_dir / "contrasts_by_seed.csv", individual, float_format="%.17g")
    save_dataframe(output_dir / "contrasts_summary.csv", summary, float_format="%.17g")
    plot_contrasts(individual, summary, output_dir / "figures", dpi)

    require(all(hashlib.sha256((input_dir / name).read_bytes()).hexdigest() == digest for name, digest in sources.items()), "Input CSVs changed during the analysis")

    save_json(output_dir / "analysis.json", {"input_dir": str(input_dir), "source_sha256": sources,
        "models": list(MODELS), "feature_sets": list(VALID_FEATURE_SETS), "fit_seeds": list(SEEDS),
        "metrics": list(METRICS), "contrast_direction": "compared - reference", "sd_ddof": 1,
        "n_input_rows": len(metrics), "n_paired_differences": len(individual), "n_summaries": len(summary)})

    return output_dir
