# retrieve or reuse a georeferenced Landsat background for the risk maps.

from __future__ import annotations
import urllib.request
from pathlib import Path
from typing import Any
from .config import resolve_project_path
from .mapping_config import RfRiskMapConfig, normalize_extent
from .macro_features import BandMapping, LandsatConfig, initialize_earth_engine, preprocess_landsat_8_9, require_ee


def landsat_thumbnail_parameters(geometry: Any, dimensions: int) -> dict[str, Any]:
    """build the RGB thumbnail settings for a supplied Earth Engine geometry."""
    return {
        "region": geometry,
        "dimensions": int(dimensions),
        "format": "png",
        "crs": "EPSG:4326",
    }


def download_landsat_background(
    output_path: Path,
    extent: tuple[float, float, float, float],
    start_date: str,
    end_date_exclusive: str,
    dimensions: int,
    credentials_path: str | Path | None,
    ee_project: str | None,
) -> Path:
    """fetch a Landsat 8/9 true-colour composite for the supplied geographic extent."""
    initialize_earth_engine(credentials_path, ee_project)
    ee_mod = require_ee()
    west, east, south, north = extent
    geometry = ee_mod.Geometry.Rectangle([west, south, east, north], proj="EPSG:4326", geodesic=False)
    config = LandsatConfig()
    bands = BandMapping()
    landsat_8 = (
        ee_mod.ImageCollection(config.landsat_8)
        .filterBounds(geometry)
        .filterDate(start_date, end_date_exclusive)
        .map(lambda image: preprocess_landsat_8_9(image, config, bands))
    )
    landsat_9 = (
        ee_mod.ImageCollection(config.landsat_9)
        .filterBounds(geometry)
        .filterDate(start_date, end_date_exclusive)
        .map(lambda image: preprocess_landsat_8_9(image, config, bands))
    )

    count_l8 = int(landsat_8.size().getInfo())
    count_l9 = int(landsat_9.size().getInfo())
    if count_l8 + count_l9 == 0:
        raise RuntimeError(f"No Landsat 8/9 scenes found from {start_date} to {end_date_exclusive}.")
    
    composite = landsat_8.merge(landsat_9).median().select(["Red", "Green", "Blue"])
    visualized = composite.visualize(bands=["Red", "Green", "Blue"], min=0.02, max=0.30, gamma=1.2)
    url = visualized.getThumbURL(landsat_thumbnail_parameters(geometry, dimensions))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".part")

    try:
        with urllib.request.urlopen(url, timeout=180) as response:
            temporary_path.write_bytes(response.read())
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return output_path


def ensure_landsat_background(config: RfRiskMapConfig) -> tuple[Path, tuple[float, float, float, float]]:
    """resolve the existing satellite PNG together with its geographic extent."""
    background_path = resolve_project_path(config.satellite_path)
    if not background_path.is_file():
        raise FileNotFoundError(f"Satellite image does not exist: {background_path}")
    return background_path, normalize_extent(config)
