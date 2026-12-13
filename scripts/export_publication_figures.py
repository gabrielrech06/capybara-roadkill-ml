#!/usr/bin/env python3
# render publication figures at 600 dpi, with vector PDFs for individual SHAP panels.

import argparse
import json
from pathlib import Path
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.ablation_analysis import plot_contrasts
from roadkill_ml.artifact_paths import create_empty_output_dir
from roadkill_ml.config import DATASET_PATH, PROJECT_ROOT, get_feature_columns, resolve_project_path
from roadkill_ml.descriptive_figures import aggregate_spatial, aggregate_temporal, load_descriptive_data, plot_annual, plot_seasonality, plot_spatial
from roadkill_ml.final_crossfit import load_completed_rankings
from roadkill_ml.final_shap import render_figures, sha256
from roadkill_ml.mapping_config import DEFAULT_BACKGROUND_PATH
from roadkill_ml.offset_figures import plot_road_offsets
from roadkill_ml.publication_style import FIGURE_STYLE
from roadkill_ml.risk_map_plots import plot_observed_predicted_km_scatter, plot_observed_predicted_map
from roadkill_ml.validation import require


DPI = 600
REPORTS = PROJECT_ROOT / "models/experiments/final/reports"
OUTPUT = "models/publication_figures"
FEATURE_SET = "BASE_KM_RS500"
MODELS = ("rf", "xgb", "mlp")


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def save_png(figure, path):
    figure.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def export_descriptive(main, supplement):
    df = load_descriptive_data(DATASET_PATH)
    require((len(df), df.Count.sum(), df.HighRisk.sum()) == (1215, 2343, 240), "Unexpected descriptive dataset totals")
    require(not df.duplicated(["Year", "Month", "Km"]).any(), "Duplicate kilometer–month records")
    annual, monthly, year_month = aggregate_temporal(df)
    with sns.axes_style("whitegrid"), plt.rc_context({"font.size": 15}):
        save_png(plot_annual(annual), main / "temporal_annual.png")
        save_png(plot_seasonality(df, monthly, year_month), main / "temporal_seasonality.png")
        save_png(plot_spatial(df, aggregate_spatial(df)), supplement / "spatial_observed.png")


def export_ablation(supplement):
    contrasts = REPORTS / "paired_contrasts"
    manifest = json.loads((contrasts / "analysis.json").read_text())
    require(all(sha256(REPORTS / "holdout_evaluation" / path) == digest
                for path, digest in manifest["source_sha256"].items()), "Holdout metrics changed")
    by_seed = read_table(contrasts / "contrasts_by_seed.csv")
    summary = read_table(contrasts / "contrasts_summary.csv")
    require((len(by_seed), len(summary)) == (1620, 54), "Incomplete ablation tables")
    plot_contrasts(by_seed, summary, supplement, DPI, filenames={
        "test_auc_roc": "ablation_auc_roc.png",
        "test_f1_macro": "ablation_f1_macro.png",
        "scale": "offset_scale_comparison.png",
    })


def export_shap(supplement):
    tree, mlp, combined = (REPORTS / name for name in ("tree_shap", "mlp_shap", "shap_comparison"))
    manifest = json.loads((combined / "analysis.json").read_text())
    require(manifest["model_output"] == "probability" and manifest["illustrative_beeswarm_seed"] == 7,
            "Unexpected SHAP output or illustrative seed")
    sources = {Path(path).relative_to(REPORTS): digest for path, digest in manifest["source_sha256"].items()}
    for source, models in ((tree, MODELS[:2]), (mlp, MODELS[2:])):
        for name in ("importance_by_seed.csv", f"feature_values/{FEATURE_SET}.csv",
                     *(f"explanations/{model}_{FEATURE_SET}_seed_7.npz" for model in models)):
            path = source / name
            require(sha256(path) == sources[path.relative_to(REPORTS)], f"SHAP source changed: {path.name}")
    name = "importance_by_seed.csv"
    importance = read_table(combined / name)
    pd.testing.assert_frame_equal(importance, pd.concat([read_table(tree / name), read_table(mlp / name)], ignore_index=True))
    feature_values = f"feature_values/{FEATURE_SET}.csv"
    values = read_table(combined / feature_values)
    for source in (tree, mlp):
        pd.testing.assert_frame_equal(values, read_table(source / feature_values))
    display = values.drop(columns="row_position")
    require(list(display.columns) == get_feature_columns(FEATURE_SET) and len(display) == 183,
            "Unexpected SHAP feature order or test size")
    render_figures(importance, None, supplement, {FEATURE_SET: display}, 30, DPI, models=MODELS,
        explanation_dirs={"rf": tree, "xgb": tree, "mlp": mlp}, png_filenames={
            "global_importance": "shap_global_importance_500m.png",
            "beeswarm_seed7": "shap_beeswarm_500m_seed7.png",
        }, individual_panels=True)
    if manifest.get("gradient_quality_review_required"):
        print("MLP SHAP retains the quality-review flag in the saved comparison manifest.")


def export_spatial(main):
    crossfit = REPORTS / "rf_crossfit"
    request, rankings = load_completed_rankings(crossfit)
    selected = rankings.loc[rankings.feature_set.eq(FEATURE_SET)]
    comparison = json.loads((crossfit / "comparison/analysis.json").read_text())
    require(sha256(crossfit / "run_config.json") == comparison["run_config_sha256"], "Cross-fit comparison protocol differs")
    top5_path = "comparison/top5_comparison.csv"
    require(sha256(crossfit / top5_path) == comparison["files"][top5_path], "Archived Top-5 changed")
    top5 = read_table(crossfit / top5_path).set_index("feature_set").loc[FEATURE_SET]
    agreement = read_table(crossfit / FEATURE_SET / "km_agreement_metrics.csv").set_index("scope").to_dict(orient="index")
    supported = agreement["supported_km"]
    require((int(supported["n_km"]), round(supported["spearman_rank_correlation"], 3), int(top5.overlap_count))
            == (18, .804, 3), "Unexpected spatial ranking results")
    background = resolve_project_path(DEFAULT_BACKGROUND_PATH)
    require([sha256(background)] == list(comparison["map_background_sha256"].values()), "Map background changed")
    plot_observed_predicted_map(selected, background, tuple(comparison["map_extent"]),
        main / "observed_vs_predicted_map_500m", dpi=DPI, background_caption=None, feature_set=FEATURE_SET,
        sparse_min_records=request["sparse_min_records"], value_limits=tuple(comparison["map_color_limits"]), png_only=True)
    plot_observed_predicted_km_scatter(selected, agreement, main / "observed_vs_predicted_km_scatter_500m",
        dpi=DPI, feature_set=FEATURE_SET, sparse_min_records=request["sparse_min_records"],
        axis_limits=tuple(tuple(limits) for limits in comparison["scatter_axis_limits"]),
        show_context=False, png_only=True)
    axis_path = PROJECT_ROOT / "assets/road_axis_br471_snv_202507a.geojson"
    corridors = {width: PROJECT_ROOT / f"data/road_offsets/offsets_{width}m.geojson" for width in (500, 1000)}
    save_png(plot_road_offsets(axis_path, corridors, selected), main / "road_aligned_offsets.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=OUTPUT, help="New or empty publication directory.")
    output = resolve_project_path(parser.parse_args().output_dir).resolve()
    protected = [PROJECT_ROOT / name for name in ("data", "assets", "images", "models/experiments", "models/tuning")]
    require(not any(output.is_relative_to(path) for path in protected), "Choose a publication directory outside the inputs")
    create_empty_output_dir(output)
    main_dir = output / "main"
    supplement = output / "supplement"
    main_dir.mkdir()
    supplement.mkdir()
    with plt.rc_context(FIGURE_STYLE):
        export_descriptive(main_dir, supplement)
        export_ablation(supplement)
        export_shap(supplement)
        export_spatial(main_dir)
    print(f"Exported 17 PNGs at {DPI} dpi and 6 vector PDFs to {output}")


if __name__ == "__main__":
    main()