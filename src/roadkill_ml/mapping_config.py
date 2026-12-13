# configure the Landsat background for full-period RF maps.

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .config import resolve_project_path


DEFAULT_BACKGROUND_FILENAME = "landsat_true_color_2022_06_2024_05.png"
DEFAULT_BACKGROUND_PATH = "assets/" + DEFAULT_BACKGROUND_FILENAME
DEFAULT_BACKGROUND_EXTENT = (-52.629889, -52.522944, -32.704722000000004, -32.51375)
DEFAULT_BACKGROUND_CAPTION = (
    "Background: Landsat 8/9 median composite, June 2022-May 2024. "
    "Imagery courtesy of USGS; processed in Google Earth Engine."
)
EXPECTED_RISK_THRESHOLD = 2.0


@dataclass
class RfRiskMapConfig:
    """store the selected satellite PNG and geographical extent."""

    satellite_path: str | Path = DEFAULT_BACKGROUND_PATH
    satellite_extent: tuple[float, float, float, float] | None = None


def normalize_extent(config: RfRiskMapConfig) -> tuple[float, float, float, float]:
    """use the known extent for the canonical PNG and validate custom extents."""
    if config.satellite_extent is None:
        canonical_background = resolve_project_path(DEFAULT_BACKGROUND_PATH)
        if resolve_project_path(config.satellite_path) != canonical_background:
            raise ValueError("A custom satellite_path requires satellite_extent (west, east, south, north).")
        return DEFAULT_BACKGROUND_EXTENT
    extent = tuple(float(value) for value in config.satellite_extent)
    if len(extent) != 4 or not np.isfinite(extent).all() or not (extent[0] < extent[1] and extent[2] < extent[3]):
        raise ValueError("satellite_extent must contain finite west < east and south < north coordinates.")
    return extent[0], extent[1], extent[2], extent[3]
