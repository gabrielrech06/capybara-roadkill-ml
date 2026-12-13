# map the archived DNIT centerline and road corridors without rebuilding them.

import json
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
import numpy as np

from .publication_style import OFFSET_LABELS
from .risk_map_plots import _add_scale_bar


CORRIDOR_COLORS = {1000: ("#F3E5BD", "#9F7A2D"), 500: ("#B4D7E8", "#346B8E")}
AXIS_COLOR = "#202525"


def polygon_paths(geometry):
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    for rings in polygons:
        yield Path.make_compound_path(*(Path(ring, closed=True) for ring in rings))


def padded_extent(paths, padding=0.075):
    vertices = np.concatenate([path.vertices for path in paths])
    west, south = vertices.min(axis=0)
    east, north = vertices.max(axis=0)
    return (west - (east - west) * padding, east + (east - west) * padding,
            south - (north - south) * padding, north + (north - south) * padding)


def plot_road_offsets(axis_path, corridor_paths, markers):
    """Plot the full study section in a single map."""
    source = json.loads(axis_path.read_text())["features"]
    axis, = [feature["geometry"] for feature in source if feature["properties"]["vl_codigo"] == "471BRS0230"]
    road_lines = [axis["coordinates"]] if axis["type"] == "LineString" else axis["coordinates"]
    corridors = {}
    for width, path in corridor_paths.items():
        features = json.loads(path.read_text())["features"]
        corridors[width] = [polygon for feature in features for polygon in polygon_paths(feature["geometry"])]

    extent = padded_extent(corridors[1000])
    west, east, south, north = extent
    fig, ax = plt.subplots(figsize=(7.2, 9.6))
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude (°)", ylabel="Latitude (°)", aspect=1 / math.cos(math.radians((south + north) / 2)))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    for width in (1000, 500):
        face, edge = CORRIDOR_COLORS[width]
        for polygon in corridors[width]:
            ax.add_patch(PathPatch(polygon, facecolor=face, edgecolor=edge, linewidth=.72, zorder=2))

    for line in road_lines:
        lon, lat = np.asarray(line).T[:2]
        ax.plot(lon, lat, color=AXIS_COLOR, linewidth=1.15, zorder=3)

    visible = markers.loc[markers.Longitude.between(west, east) & markers.Latitude.between(south, north)]
    ax.scatter(visible.Longitude, visible.Latitude, s=12, facecolor="white", edgecolor=AXIS_COLOR, linewidth=.7, zorder=4)
    for row in visible.itertuples():
        ax.annotate(str(row.Km), (row.Longitude, row.Latitude), xytext=(6, 2), textcoords="offset points",
            fontsize=9, va="center", zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": .6, "alpha": .85})
    ax.annotate("", (.09, .92), (.09, .82), xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": AXIS_COLOR, "lw": 1.2})
    ax.text(.09, .95, "N", transform=ax.transAxes, ha="center", va="center", color=AXIS_COLOR, fontsize=9)
    _add_scale_bar(ax, extent)

    legend = [
        Line2D([], [], color=AXIS_COLOR, label="DNIT BR-471 centerline"),
        Line2D([], [], color=AXIS_COLOR, marker="o", markerfacecolor="white", linestyle="none", label="Kilometer reference"),
        *(Patch(facecolor=CORRIDOR_COLORS[width][0], edgecolor=CORRIDOR_COLORS[width][1],
                label=f"{OFFSET_LABELS[width]} corridor") for width in (500, 1000)),
    ]
    fig.suptitle("Roadside offsets along BR-471 at Taim", fontsize=13, fontweight="bold", y=.975)
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .048))
    fig.text(.5, .028, "Taim, Rio Grande do Sul, Brazil · DNIT SNV 202507A", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .105, 1, .95))
    return fig
