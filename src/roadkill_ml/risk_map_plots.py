# render spatial maps, longitudinal profiles and observed-versus-predicted score figures.

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from .mapping_config import DEFAULT_BACKGROUND_CAPTION
from .publication_style import FEATURE_SET_LABELS, HI_PROPORTION, HI_SCORE, MODEL_COLORS


MAP_COLORMAP = "YlOrRd"
MAP_COLOR_MIN = 0.0
MAP_COLOR_MAX = 0.5
MAP_MARKER_SIZE = 58.0


def require_matplotlib():
    """load pyplot with a noninteractive backend for saving article figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save_figure(fig, output_stem: Path, dpi: int = 400, *, png_only: bool = False) -> tuple[Path, ...]:
    """save a mapping figure and return the exported paths."""
    png_path = output_stem.with_suffix(".png")
    svg_path = output_stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if png_only:
        return (png_path,)
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    return png_path, svg_path


def _soften_background(background: np.ndarray, desaturation: float = 0.30) -> np.ndarray:
    """normalize and desaturate the satellite raster beneath the risk markers."""
    image = np.asarray(background, dtype=float)

    if image.max() > 1.0:
        image = image / 255.0
    if image.ndim == 2:
        rgb = np.repeat(image[..., None], 3, axis=2)
    else:
        rgb = image[..., :3]

    luminance = np.sum(rgb * np.asarray([0.2126, 0.7152, 0.0722]), axis=2, keepdims=True)
    return np.clip((1.0 - desaturation) * rgb + desaturation * luminance, 0.0, 1.0)


def _add_compass_rose(ax, centre_x: float = 0.90, centre_y: float = 0.13) -> None:
    """draw an eight-point compass rose in axes-relative coordinates."""
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.patches import Circle, Polygon
    from matplotlib.text import Text

    size = 46.0
    centre = size / 2.0
    drawing = DrawingArea(size, size, clip=False)
    drawing.add_artist(
        Circle(
            (centre, centre),
            radius=21.0,
            facecolor="white",
            edgecolor="none",
            alpha=0.62,
        )
    )
    drawing.add_artist(
        Line2D(
            [centre - 10.0, centre + 10.0],
            [centre, centre],
            color="#454545",
            linewidth=0.8,
        )
    )
    drawing.add_artist(
        Line2D(
            [centre, centre],
            [centre - 10.0, centre + 10.0],
            color="#454545",
            linewidth=0.8,
        )
    )
    points = {
        "north": [(centre, centre + 11.5), (centre - 5.8, centre), (centre + 5.8, centre)],
        "south": [(centre, centre - 11.5), (centre - 3.3, centre), (centre + 3.3, centre)],
        "east": [(centre + 11.5, centre), (centre, centre - 2.5), (centre, centre + 2.5)],
        "west": [(centre - 11.5, centre), (centre, centre - 2.5), (centre, centre + 2.5)],
    }

    for direction, vertices in points.items():
        highlighted = direction == "north"
        drawing.add_artist(
            Polygon(
                vertices,
                closed=True,
                facecolor="#202020" if highlighted else "white",
                edgecolor="#202020",
                linewidth=0.7,
            )
        )

    for label, x, y in (
        ("N", centre, centre + 18.0),
        ("E", centre + 18.0, centre),
        ("S", centre, centre - 18.0),
        ("W", centre - 18.0, centre),
    ):
        drawing.add_artist(
            Text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=5.8,
                fontweight="bold" if label == "N" else "normal",
                color="#202020",
            )
        )

    ax.add_artist(
        AnnotationBbox(
            drawing,
            (centre_x, centre_y),
            xycoords=ax.transAxes,
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0.0,
            zorder=9,
        )
    )


def _add_scale_bar(ax, extent: tuple[float, float, float, float], length_km: float = 5.0):
    """draw an approximate kilometer scale using the map extent and central latitude."""
    west, east, south, north = extent
    centre_latitude = (south + north) / 2.0
    longitude_degrees = length_km / (111.32 * math.cos(math.radians(centre_latitude)))
    x_start = east - 0.07 * (east - west) - longitude_degrees
    y = south + 0.055 * (north - south)

    ax.plot([x_start, x_start + longitude_degrees], [y, y], color="white", linewidth=5, solid_capstyle="butt", zorder=10)
    ax.plot([x_start, x_start + longitude_degrees], [y, y], color="#222222", linewidth=2.2, solid_capstyle="butt", zorder=11)
    ax.text(
        x_start + longitude_degrees / 2.0,
        y + 0.012 * (north - south),
        f"{length_km:g} km",
        color="#222222",
        fontsize=7,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=12,
        bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.0},
    )


def _plot_contiguous_road_trace(ax, summary) -> None:
    """draw the observed road trace without bridging missing kilometer positions."""
    km_values = summary["Km"].to_numpy(dtype=int)
    break_positions = np.where(np.diff(km_values) > 1)[0] + 1

    for positions in np.split(np.arange(len(summary)), break_positions):
        if len(positions) < 2:
            continue
        subset = summary.iloc[positions]
        ax.plot(subset["Longitude"], subset["Latitude"], color="white", linewidth=5.5, alpha=0.90, zorder=2)
        ax.plot(subset["Longitude"], subset["Latitude"], color="#777777", linewidth=3.2, alpha=0.85, zorder=3)


def _plot_risk_segments(ax, summary, value_column: str, cmap: str, norm) -> None:
    """draw adjacent road segments coloured by the supplied risk summary column."""
    from matplotlib.collections import LineCollection

    km_values = summary["Km"].to_numpy(dtype=int)
    coordinates = summary[["Longitude", "Latitude"]].to_numpy(dtype=float)
    values = summary[value_column].to_numpy(dtype=float)
    valid_pairs = np.diff(km_values) == 1
    if not valid_pairs.any():
        return
    
    segments = np.stack([coordinates[:-1][valid_pairs], coordinates[1:][valid_pairs]], axis=1)
    segment_values = (values[:-1][valid_pairs] + values[1:][valid_pairs]) / 2.0
    collection = LineCollection(segments, cmap=cmap, norm=norm, linewidths=3.5, alpha=0.96, capstyle="round", zorder=4)
    collection.set_array(segment_values)
    ax.add_collection(collection)


def plot_observed_predicted_map(
    km_summary,
    background_path: Path,
    background_extent: tuple[float, float, float, float],
    output_stem: Path,
    dpi: int = 400,
    background_caption: str | None = DEFAULT_BACKGROUND_CAPTION,
    feature_set: str | None = None,
    sparse_min_records: int = 10,
    value_limits: tuple[float, float] | None = None,
    *,
    png_only: bool = False,
) -> tuple[Path, ...]:
    """draw observed and OOF predicted kilometer intensity over the georeferenced satellite PNG."""
    plt = require_matplotlib()
    from matplotlib import patheffects
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    extent = background_extent
    background = _soften_background(plt.imread(background_path))
    west, east, south, north = extent
    summary = km_summary.sort_values("Km").reset_index(drop=True)
    sparse = summary["sparse_support"].to_numpy(dtype=bool)
    color_min, color_max = value_limits or (MAP_COLOR_MIN, MAP_COLOR_MAX)
    norm = Normalize(vmin=color_min, vmax=color_max)
    cmap = MAP_COLORMAP
    panels = (
        (f"(A) Observed {HI_PROPORTION}", "observed_high_risk_proportion"),
        (f"(B) {HI_SCORE[0].upper() + HI_SCORE[1:]}", "predicted_high_risk_probability"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 11.5 if feature_set else 10.5), sharex=True, sharey=True)
    scatter = None

    for ax, (title, value_column) in zip(axes, panels):
        ax.imshow(background, extent=(west, east, south, north), origin="upper", alpha=0.82, zorder=0)
        _plot_contiguous_road_trace(ax, summary)
        _plot_risk_segments(ax, summary, value_column, cmap, norm)
        scatter = ax.scatter(
            summary.loc[~sparse, "Longitude"],
            summary.loc[~sparse, "Latitude"],
            c=summary.loc[~sparse, value_column],
            cmap=cmap,
            norm=norm,
            s=MAP_MARKER_SIZE,
            edgecolor="#5B4636",
            linewidth=0.75,
            alpha=0.97,
            zorder=5,
        )

        if sparse.any():
            ax.scatter(
                summary.loc[sparse, "Longitude"],
                summary.loc[sparse, "Latitude"],
                c=summary.loc[sparse, value_column],
                cmap=cmap,
                norm=norm,
                marker="X",
                s=MAP_MARKER_SIZE,
                edgecolor="#202020",
                linewidth=0.9,
                zorder=7,
            )

        for position, row in summary.iterrows():
            offset = (6, 0) if position % 2 == 0 else (-6, 0)
            align = "left" if position % 2 == 0 else "right"
            annotation = ax.annotate(
                str(int(row["Km"])),
                (float(row["Longitude"]), float(row["Latitude"])),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                va="center",
                fontsize=6.7,
                color="#222222",
                fontweight="bold",
                zorder=8,
            )
            annotation.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="white")])

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_aspect(1.0 / math.cos(math.radians((south + north) / 2.0)))
        ax.set_xlabel("Longitude")
        ax.grid(False)
        _add_compass_rose(ax)
        _add_scale_bar(ax, extent)
    axes[0].set_ylabel("Latitude")

    assert scatter is not None
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89 if feature_set else 0.93, bottom=0.15, wspace=0.06)
    colorbar_axis = fig.add_axes([0.25, 0.075, 0.50, 0.018])
    values = summary[["observed_high_risk_proportion", "predicted_high_risk_probability"]].to_numpy()
    below, above = bool((values < color_min).any()), bool((values > color_max).any())
    extension = "both" if below and above else "min" if below else "max" if above else "neither"
    colorbar = fig.colorbar(scatter, cax=colorbar_axis, orientation="horizontal",
        extend=extension if value_limits else "max", ticks=np.linspace(color_min, color_max, 6))
    colorbar.set_label(f"{HI_PROPORTION} / {HI_SCORE}")
    
    supported_handle = Line2D(
        [],
        [],
        marker="o",
        linestyle="None",
        markersize=11.0,
        markerfacecolor="#E3E3E3",
        markeredgecolor="#555555",
        markeredgewidth=0.7,
        label=f"n ≥ {sparse_min_records}",
    )
    sparse_handle = Line2D(
        [],
        [],
        marker="X",
        linestyle="None",
        markersize=11.0,
        markerfacecolor="#E3E3E3",
        markeredgecolor="#202020",
        markeredgewidth=0.9,
        label=f"n < {sparse_min_records}",
    )

    legend_centre_x = (axes[0].get_position().x1 + axes[1].get_position().x0) / 2.0
    legend = fig.legend(
        handles=[supported_handle, sparse_handle],
        title="Record support",
        loc="center",
        bbox_to_anchor=(legend_centre_x, 0.50),
        frameon=True,
        facecolor="#F0F0F0",
        edgecolor="#B5B5B5",
        framealpha=0.92,
        fontsize=11.0,
        title_fontsize=11.3,
        labelspacing=0.55,
        handletextpad=0.7,
        handlelength=1.1,
        borderpad=0.95,
    )
    legend.get_frame().set_linewidth(0.6)

    fig.suptitle(
        "Observed and cross-fitted HI along BR-471",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    if feature_set:
        fig.text(0.5, 0.94, FEATURE_SET_LABELS[feature_set], ha="center", va="top", fontsize=11.5)
    if background_caption:
        fig.text(0.5, 0.015, f"Data period: June 2002-May 2024. {background_caption}", ha="center", fontsize=8)
    paths = _save_figure(fig, output_stem, dpi=dpi, png_only=png_only)
    plt.close(fig)

    return paths


def _longitudinal_km_sequence(km_summary):
    """build an ordered kilometer axis that retains gaps between sampled road stretches."""
    if km_summary.empty:
        raise ValueError("Km risk summary must not be empty.")
    
    summary = km_summary.copy()
    km_values = summary["Km"].to_numpy(dtype=float)
    if not np.isfinite(km_values).all() or not np.equal(km_values, np.floor(km_values)).all():
        raise ValueError("Km values must be finite integers for longitudinal plotting.")
    
    summary["Km"] = km_values.astype(int)
    if summary["Km"].duplicated().any():
        duplicates = sorted(summary.loc[summary["Km"].duplicated(keep=False), "Km"].unique().tolist())
        raise ValueError(f"Km risk summary contains duplicate Kms: {duplicates}")
    
    complete_kms = np.arange(int(summary["Km"].min()), int(summary["Km"].max()) + 1, dtype=int)
    profile = summary.set_index("Km").reindex(complete_kms).rename_axis("Km").reset_index()
    profile["missing_km"] = profile["n_records"].isna()
    
    return profile


def plot_longitudinal_risk_profile(km_summary, output_stem: Path, sparse_min_records: int = 10, dpi: int = 400,
        feature_set: str | None = None, value_limits: tuple[float, float] | None = None) -> tuple[Path, Path]:
    """plot observed/predicted intensity with a shared kilometers support panel."""
    plt = require_matplotlib()
    from matplotlib.lines import Line2D

    profile = _longitudinal_km_sequence(km_summary)
    x = profile["Km"].to_numpy(dtype=int)
    present = ~profile["missing_km"].to_numpy(dtype=bool)
    sparse = present & profile["sparse_support"].fillna(False).to_numpy(dtype=bool)
    supported = present & ~sparse
    observed = profile["observed_high_risk_proportion"].to_numpy(dtype=float)
    predicted = profile["predicted_high_risk_probability"].to_numpy(dtype=float)
    observed_color = "#0072B2"
    predicted_color = "#D55E00"

    fig, (ax_risk, ax_support) = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True, gridspec_kw={"height_ratios": (3.3, 1.0), "hspace": 0.06})
    ax_risk.plot(x, observed, color=observed_color, linewidth=1.8, zorder=2)
    ax_risk.plot(x, predicted, color=predicted_color, linewidth=1.8, zorder=2)
    ax_risk.scatter(
        x[supported],
        observed[supported],
        marker="o",
        s=52,
        facecolor=observed_color,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )
    ax_risk.scatter(
        x[supported],
        predicted[supported],
        marker="s",
        s=48,
        facecolor=predicted_color,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )
    for values, color in ((observed, observed_color), (predicted, predicted_color)):
        ax_risk.scatter(
            x[sparse],
            values[sparse],
            marker="X",
            s=82,
            facecolor=color,
            edgecolor="#202020",
            linewidth=0.8,
            zorder=5,
        )

    legend_handles = [
        Line2D(
            [],
            [],
            color=observed_color,
            marker="o",
            markeredgecolor="white",
            linewidth=1.8,
            label="Observed proportion",
        ),
        Line2D(
            [],
            [],
            color=predicted_color,
            marker="s",
            markeredgecolor="white",
            linewidth=1.8,
            label="Cross-fitted predicted score",
        ),
        Line2D(
            [],
            [],
            color="#303030",
            marker="X",
            linestyle="None",
            markersize=7.5,
            label=f"Sparse support (n < {sparse_min_records})",
        ),
    ]
    legend = ax_risk.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="#F3F3F3",
        edgecolor="#B5B5B5",
        framealpha=0.92,
        fontsize=9,
        ncol=1,
    )
    legend.get_frame().set_linewidth(0.6)
    ax_risk.set_ylim(*(value_limits or (0.0, 1.05)))
    ax_risk.set_ylabel("High-intensity proportion / predicted score")
    ax_risk.set_title(
        "Longitudinal profile of observed and predicted high-intensity capybara records along BR-471"
        + (f"\n{feature_set}" if feature_set else ""),
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax_risk.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.75)
    ax_risk.spines[["top", "right"]].set_visible(False)

    support_data = profile.loc[present]
    support_colors = np.where(support_data["sparse_support"].to_numpy(dtype=bool), "#D8A13B", "#B9B9B9")
    bars = ax_support.bar(
        support_data["Km"],
        support_data["n_records"],
        width=0.72,
        color=support_colors,
        edgecolor="#666666",
        linewidth=0.55,
        zorder=2,
    )
    for bar, is_sparse in zip(bars, support_data["sparse_support"].to_numpy(dtype=bool)):
        if is_sparse:
            bar.set_hatch("///")
    ax_support.axhline(
        sparse_min_records,
        color="#777777",
        linestyle=(0, (4, 3)),
        linewidth=0.9,
        zorder=1,
    )
    ax_support.text(
        0.01,
        sparse_min_records,
        f" n = {sparse_min_records} threshold",
        transform=ax_support.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color="#5A5A5A",
        fontsize=7.5,
    )
    maximum_support = float(support_data["n_records"].max())
    ax_support.set_ylim(0.0, maximum_support * 1.14)
    ax_support.set_ylabel("Records (n)")
    ax_support.set_xlabel("BR-471 kilometer marker (Km)")
    ax_support.set_xticks(x)
    ax_support.tick_params(axis="x", labelsize=8)
    ax_support.grid(axis="y", color="#E1E1E1", linewidth=0.5, alpha=0.7)
    ax_support.spines[["top", "right"]].set_visible(False)
    ax_support.set_xlim(float(x.min()) - 0.6, float(x.max()) + 0.6)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.16)
    fig.text(0.5, 0.025, "Data period: June 2002-May 2024.", ha="center", fontsize=8)
    paths = _save_figure(fig, output_stem, dpi=dpi)
    plt.close(fig)
    return paths


def _annotate_km_scatter_labels(fig, ax, summary, reserved_artists: Sequence[Any]) -> None:
    """place kilometer labels while avoiding markers, annotations and plot boundaries."""
    from matplotlib import patheffects
    from matplotlib.transforms import Bbox

    candidates = (
        (7, 7),
        (7, -10),
        (-7, 7),
        (-7, -10),
        (15, 0),
        (-15, 0),
        (0, 15),
        (0, -15),
        (19, 10),
        (19, -12),
        (-19, 10),
        (-19, -12),
        (27, 0),
        (-27, 0),
        (0, 23),
        (0, -23),
        (27, 18),
        (27, -20),
        (-27, 18),
        (-27, -20),
        (36, 0),
        (-36, 0),
    )
    preferred_offsets = {
        524: (-10, -9),
        527: (24, -18),
        530: (8, 14),
        531: (24, 18),
    }
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bounds = ax.get_window_extent(renderer)
    occupied = [artist.get_window_extent(renderer).expanded(1.05, 1.08) for artist in reserved_artists]
    marker_radius = fig.dpi * 3.0 / 72.0
    point_positions = ax.transData.transform(summary[["observed_high_risk_proportion", "predicted_high_risk_probability"]].to_numpy(dtype=float))
    occupied.extend(
        Bbox.from_extents(x - marker_radius, y - marker_radius, x + marker_radius, y + marker_radius)
        for x, y in point_positions
    )

    for position, row in summary.iterrows():
        x_value = float(row["observed_high_risk_proportion"])
        y_value = float(row["predicted_high_risk_probability"])
        ordered_candidates = list(candidates)
        if position % 2:
            ordered_candidates = ordered_candidates[1::2] + ordered_candidates[::2]
        km = int(row["Km"])
        if km in preferred_offsets:
            preferred = preferred_offsets[km]
            ordered_candidates = [preferred, *(offset for offset in ordered_candidates if offset != preferred)]
        if x_value < 0.04:
            ordered_candidates.sort(key=lambda offset: (offset[0] < 0, abs(offset[1]), abs(offset[0])))
        elif x_value > 0.96:
            ordered_candidates.sort(key=lambda offset: (offset[0] > 0, abs(offset[1]), abs(offset[0])))

        chosen = None
        chosen_bounds = None
        for dx, dy in ordered_candidates:
            annotation = ax.annotate(
                str(int(row["Km"])),
                (x_value, y_value),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top",
                fontsize=7.2,
                color="#222222",
                fontweight="bold" if bool(row["sparse_support"]) else "normal",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#777777",
                    "linewidth": 0.45,
                    "shrinkA": 1.0,
                    "shrinkB": 4.0,
                },
                zorder=5,
            )
            annotation.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="white")])
            fig.canvas.draw()
            bounds = annotation.get_window_extent(renderer)
            inside_axes = (
                bounds.x0 >= axes_bounds.x0
                and bounds.x1 <= axes_bounds.x1
                and bounds.y0 >= axes_bounds.y0
                and bounds.y1 <= axes_bounds.y1
            )
            overlaps = any(bounds.overlaps(existing) for existing in occupied)
            if inside_axes and not overlaps:
                chosen = annotation
                chosen_bounds = bounds
                break
            annotation.remove()

        if chosen is None:
            dx, dy = ordered_candidates[-1]
            chosen = ax.annotate(
                str(int(row["Km"])),
                (x_value, y_value),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top",
                fontsize=7.2,
                color="#222222",
                fontweight="bold" if bool(row["sparse_support"]) else "normal",
                arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.45, "shrinkB": 4.0},
                zorder=5,
            )
            chosen.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="white")])
            fig.canvas.draw()
            chosen_bounds = chosen.get_window_extent(renderer)
        occupied.append(chosen_bounds.expanded(1.12, 1.18))


def plot_observed_predicted_km_scatter(
    km_summary,
    km_agreement: dict[str, dict[str, float | int]],
    output_stem: Path,
    sparse_min_records: int = 10,
    dpi: int = 400,
    feature_set: str | None = None,
    axis_limits: tuple[tuple[float, float], tuple[float, float]] | None = None,
    *,
    show_context: bool = True,
    png_only: bool = False,
) -> tuple[Path, ...]:
    """compare kilometer intensity scores and annotate agreement among supported segments."""
    plt = require_matplotlib()
    summary = (
        km_summary.loc[~km_summary["sparse_support"]]
        .sort_values("Km")
        .reset_index(drop=True)
    )
    observed = summary["observed_high_risk_proportion"].to_numpy(dtype=float)
    predicted = summary["predicted_high_risk_probability"].to_numpy(dtype=float)
    supported_color = MODEL_COLORS["rf"]

    fig, ax = plt.subplots(figsize=(8.2, 6.7))
    ax.scatter(
        observed,
        predicted,
        marker="o",
        s=78,
        facecolor=supported_color,
        edgecolor="white",
        linewidth=0.85,
        zorder=3,
    )

    supported_metrics = km_agreement["supported_km"]
    spearman = float(supported_metrics["spearman_rank_correlation"])
    n_supported = int(supported_metrics["n_km"])
    agreement_label = rf"Spearman $\hat{{\rho}} = {spearman:.3f}$"
    if show_context:
        agreement_label += f"\n{n_supported} km with ≥ {sparse_min_records} records"
    else:
        agreement_label += rf" ($n = {n_supported}$)"
    agreement_text = ax.text(
        0.035,
        0.045,
        agreement_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        bbox={"facecolor": "#F3F3F3", "edgecolor": "#B5B5B5", "alpha": 0.92, "pad": 5.0},
        zorder=6,
    )

    x_limits, y_limits = axis_limits or ((0.0, 0.4), (0.0, 0.5))
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    if axis_limits is None:
        ax.set_xticks(np.arange(0.0, 0.41, 0.1))
        ax.set_yticks(np.arange(0.0, 0.51, 0.1))
    ax.set_xlabel(f"Observed {HI_PROPORTION}")
    ax.set_ylabel(HI_SCORE[0].upper() + HI_SCORE[1:])
    fig.suptitle("Rank agreement by kilometer", fontsize=15, fontweight="bold", y=0.97)
    if feature_set:
        ax.set_title(FEATURE_SET_LABELS[feature_set], fontsize=11, fontweight="normal", pad=8)
    ax.grid(color="#DEDEDE", linewidth=0.6, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.975, top=0.88 if feature_set else 0.91,
                        bottom=0.15 if show_context else 0.12)
    _annotate_km_scatter_labels(fig, ax, summary, (agreement_text,))
    if show_context:
        fig.text(0.5, 0.025, "Data period: June 2002-May 2024.", ha="center", fontsize=8)
    paths = _save_figure(fig, output_stem, dpi=dpi, png_only=png_only)
    plt.close(fig)
    
    return paths
