# landsat monthly spectral extraction using road-corridor polygons.

from __future__ import annotations
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from roadkill_ml.config import resolve_project_path
from roadkill_ml.data import filter_analysis_period

DEFAULT_INDICES = ("NDVI", "NDMI", "MNDWI", "LST")
KEYS = ["Year", "Month", "Km"]
ee = None


@dataclass(frozen=True)
class LandsatConfig:
    """store Landsat collections, QA bits, scaling factors and extraction geometry settings."""

    scale: int = 30
    crs: str = "EPSG:32722"
    landsat_5: str = "LANDSAT/LT05/C02/T1_L2"
    landsat_7: str = "LANDSAT/LE07/C02/T1_L2"
    landsat_8: str = "LANDSAT/LC08/C02/T1_L2"
    landsat_9: str = "LANDSAT/LC09/C02/T1_L2"
    optical_scale: float = 0.0000275
    optical_offset: float = -0.2
    thermal_scale: float = 0.00341802
    thermal_offset: float = 149.0
    qa_fill_bit: int = 0
    qa_dilated_cloud_bit: int = 1
    qa_cirrus_bit: int = 2
    qa_cloud_bit: int = 3
    qa_cloud_shadow_bit: int = 4
    strict_quality: bool = False


@dataclass(frozen=True)
class BandMapping:
    """store source-band mappings for the common optical and thermal band names."""

    harmonized: tuple[str, ...] = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2", "Thermal")
    landsat_5_7: tuple[str, ...] = ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B6")
    landsat_8_9: tuple[str, ...] = ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10")


def require_ee():
    """import Earth Engine lazily and reuse the loaded module."""
    global ee
    if ee is None:
        import ee as ee_module
        ee = ee_module
    return ee


def get_ee_project(project: str | None = None) -> str | None:
    """resolve the explicit Earth Engine project or supported environment variables."""
    return project or os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("EARTHENGINE_PROJECT") or os.getenv("EE_PROJECT")


def initialize_earth_engine(credentials_path: str | Path | None = None, project: str | None = None, interactive: bool = True) -> None:
    """initialize Earth Engine with service-account, default or interactive credentials."""
    ee_mod = require_ee()
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    if load_dotenv is not None:
        load_dotenv()

    ee_project = get_ee_project(project)
    initialize_kwargs = {"project": ee_project} if ee_project else {}
    credentials_candidate = credentials_path or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

    if credentials_candidate:
        credentials_file = Path(credentials_candidate).expanduser()
        if not credentials_file.is_absolute():
            credentials_file = resolve_project_path(credentials_file)
        if credentials_file.exists():
            try:
                credentials_info = json.loads(credentials_file.read_text(encoding="utf-8"))
                service_account = credentials_info.get("client_email")
                credentials = ee_mod.ServiceAccountCredentials(email=service_account, key_file=str(credentials_file))
                ee_mod.Initialize(credentials, **initialize_kwargs)
                print("Earth Engine initialized with service account.")
                return
            except Exception as exc:
                if not interactive:
                    raise RuntimeError("Earth Engine service-account initialization failed; check credentials and project locally.") from exc
                print(f"Service account initialization failed: {exc}")
                print("Falling back to default or interactive Earth Engine authentication.")

    try:
        ee_mod.Initialize(**initialize_kwargs)
        print("Earth Engine initialized with default credentials.")
    except Exception as exc:
        if not interactive:
            raise RuntimeError("Earth Engine initialization unavailable. Configure --ee-project and valid local credentials; run earthengine authenticate locally if needed.") from exc
        if "no project found" in str(exc).lower():
            raise RuntimeError("Earth Engine requires a Google Cloud project. Pass --ee-project PROJECT_ID or set GOOGLE_CLOUD_PROJECT, EARTHENGINE_PROJECT, or EE_PROJECT.") from exc

        print("Authenticating Earth Engine...")
        ee_mod.Authenticate()
        ee_mod.Initialize(**initialize_kwargs)
        print("Earth Engine authenticated and initialized.")


def apply_qa_mask(image: Any, config: LandsatConfig) -> Any:
    """mask fill, dilated cloud, cirrus, cloud and cloud-shadow pixels with QA bits."""
    qa = image.select("QA_PIXEL")
    fill_mask = qa.bitwiseAnd(1 << config.qa_fill_bit).eq(0)
    dilated_cloud_mask = qa.bitwiseAnd(1 << config.qa_dilated_cloud_bit).eq(0)
    cirrus_mask = qa.bitwiseAnd(1 << config.qa_cirrus_bit).eq(0)
    cloud_mask = qa.bitwiseAnd(1 << config.qa_cloud_bit).eq(0)
    shadow_mask = qa.bitwiseAnd(1 << config.qa_cloud_shadow_bit).eq(0)
    combined_mask = fill_mask.And(dilated_cloud_mask).And(cirrus_mask).And(cloud_mask).And(shadow_mask)
    if config.strict_quality:
        # retain water. QA_RADSAT also flags dropped pixels and terrain occlusion.
        combined_mask = combined_mask.And(qa.bitwiseAnd(1 << 5).eq(0)).And(image.select("QA_RADSAT").eq(0))
    return image.updateMask(combined_mask)


def apply_scaling_factors(image: Any, config: LandsatConfig) -> Any:
    """convert collection optical and thermal bands using their scale and offset factors."""
    optical_scaled = image.select(["SR_B.*"]).multiply(config.optical_scale).add(config.optical_offset)
    thermal_scaled = image.select(["ST_B.*"]).multiply(config.thermal_scale).add(config.thermal_offset)

    if config.strict_quality:
        thermal_scaled = thermal_scaled.updateMask(image.select("ST_QA").mask())

    return image.addBands(optical_scaled, overwrite=True).addBands(thermal_scaled, overwrite=True)


def clamp_optical_bands(image: Any) -> Any:
    """clamp reflectance to [0, 1] before compositing."""
    optical_clamped = image.select(["SR_B.*"]).clamp(0, 1)
    return image.addBands(optical_clamped, overwrite=True)


def harmonize_landsat_5_7(image: Any, bands: BandMapping) -> Any:
    """rename Landsat 5/7 source bands to the common optical and thermal names."""
    return image.select(list(bands.landsat_5_7), list(bands.harmonized))


def harmonize_landsat_8_9(image: Any, bands: BandMapping) -> Any:
    """rename Landsat 8/9 source bands to the common optical and thermal names."""
    return image.select(list(bands.landsat_8_9), list(bands.harmonized))


def preprocess_landsat_5_7(image: Any, config: LandsatConfig, bands: BandMapping) -> Any:
    """mask, scale, clamp and harmonize Landsat 5/7 while retaining image properties."""
    masked = apply_qa_mask(image, config)
    scaled = apply_scaling_factors(masked, config)
    clamped = clamp_optical_bands(scaled)
    harmonized = harmonize_landsat_5_7(clamped, bands)
    return harmonized.copyProperties(image, image.propertyNames())


def preprocess_landsat_8_9(image: Any, config: LandsatConfig, bands: BandMapping) -> Any:
    """mask, scale, clamp and harmonize Landsat 8/9 while retaining image properties."""
    masked = apply_qa_mask(image, config)
    scaled = apply_scaling_factors(masked, config)
    clamped = clamp_optical_bands(scaled)
    harmonized = harmonize_landsat_8_9(clamped, bands)
    return harmonized.copyProperties(image, image.propertyNames())


def compute_ndvi(image: Any) -> Any:
    """calculate NDVI from the harmonized near-infrared and red bands."""
    return image.normalizedDifference(["NIR", "Red"]).rename("NDVI")


def compute_ndmi(image: Any) -> Any:
    """calculate NDMI from the harmonized near-infrared and first shortwave-infrared bands."""
    return image.normalizedDifference(["NIR", "SWIR1"]).rename("NDMI")


def compute_mndwi(image: Any) -> Any:
    """calculate MNDWI from the harmonized green and first shortwave-infrared bands."""
    return image.normalizedDifference(["Green", "SWIR1"]).rename("MNDWI")


def compute_lst(image: Any) -> Any:
    """convert the scaled thermal band from kelvin to degrees Celsius as LST."""
    return image.select("Thermal").subtract(273.15).rename("LST")


def compute_all_indices(image: Any) -> Any:
    """combine NDVI, NDMI, MNDWI and LST in the output band order."""
    return compute_ndvi(image).addBands([compute_ndmi(image), compute_mndwi(image), compute_lst(image)])


def monthly_landsat_collection(year, month, geometry, config):
    """collections and preprocessing for the monthly pipeline."""
    ee_mod = require_ee()
    start = ee_mod.Date.fromYMD(int(year), int(month), 1)
    end = start.advance(1, 'month')
    bands = BandMapping()
    collections = []

    for name, eligible, preprocess in (
        (config.landsat_5, year <= 2012, preprocess_landsat_5_7),
        (config.landsat_7, year >= 1999, preprocess_landsat_5_7),
        (config.landsat_8, year >= 2013, preprocess_landsat_8_9),
        (config.landsat_9, year >= 2021, preprocess_landsat_8_9),
    ):
        if eligible:
            def prepare(image, fn=preprocess):
                return fn(image, config, bands)

            collection = ee_mod.ImageCollection(name).filterBounds(geometry).filterDate(start, end).map(prepare)
            collections.append(collection)

    merged = collections[0]
    for collection in collections[1:]:
        merged = merged.merge(collection)

    return merged


def create_road_features(rows, geometries):
    """associate each observation with its Km polygon and row identity."""
    ee_mod = require_ee()

    return ee_mod.FeatureCollection([
        ee_mod.Feature(ee_mod.Geometry(geometries[int(row.Km)], proj='EPSG:4326', geodesic=False), {'row_id': int(row.row_id), 'Km': int(row.Km)})
        for row in rows.itertuples(index=False)
    ])


@dataclass(frozen=True)
class OffsetExtractionConfig:
    """store extraction inputs, scales and Earth Engine settings."""

    input_csv: str | Path
    geometry_dir: str | Path = 'data/road_offsets'
    output_dir: str | Path = 'data'
    offsets: tuple[int, ...] = (500, 1000)
    batch_size: int = 50
    crs: str = 'EPSG:32722'
    retries: int = 3
    credentials_path: str | Path | None = None
    ee_project: str | None = None


def feature_columns(offset_m):
    """name the eight spectral attributes for the selected offset."""
    suffix = {500: '500m', 1000: '1km'}[offset_m]
    return [f'{index}_{stat}_{suffix}' for index in DEFAULT_INDICES for stat in ('mean', 'std')]


def load_offset_inputs(config):
    """read observation keys and the polygon collections."""
    from shapely.geometry import shape

    rows = pd.read_csv(resolve_project_path(config.input_csv), usecols=KEYS)

    for key in KEYS:
        values = pd.to_numeric(rows[key], errors='raise')
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
            raise ValueError(f'{key} must contain finite integers.')
        rows[key] = values.astype(int)

    if not rows.Month.between(1, 12).all():
        raise ValueError('Month must be between 1 and 12.')
    rows = filter_analysis_period(rows).reset_index(drop=True)
    if rows.empty or rows.duplicated(KEYS).any():
        raise ValueError('Observation keys must be nonempty and unique.')

    rows['row_id'] = np.arange(len(rows))
    geometries = {}
    for width in (500, 1000):
        path = resolve_project_path(config.geometry_dir) / f'offsets_{width}m.geojson'
        features = json.loads(path.read_text())['features']
        polygons = {int(f['properties']['Km']): f['geometry'] for f in features}

        if len(polygons) != len(features) or not set(rows.Km) <= polygons.keys():
            raise ValueError(f'Missing or duplicate Km polygons at {width} m.')
        if any(f['properties'].get('offset_m') != width for f in features):
            raise ValueError(f'Polygon scale mismatch at {width} m.')
        if any(g['type'] not in ('Polygon', 'MultiPolygon') or not shape(g).is_valid for g in polygons.values()):
            raise ValueError(f'Invalid road polygon at {width} m.')

        geometries[width] = polygons

    return rows, geometries


def get_monthly_composite(year, month, geometry, config):
    """use the same scenes for both scales, then take the monthly band median."""
    ee_mod = require_ee()
    collection = monthly_landsat_collection(year, month, geometry, config)
    scene_ids = collection.aggregate_array('LANDSAT_PRODUCT_ID').getInfo()
    if not scene_ids:
        return None
    return collection.filter(ee_mod.Filter.inList('LANDSAT_PRODUCT_ID', scene_ids)).median()


def extract_indices_stats(image, features, config):
    """reduce index bands to spatial means and standard deviations."""
    ee_mod = require_ee()
    reducer = ee_mod.Reducer.mean().combine(reducer2=ee_mod.Reducer.stdDev(), sharedInputs=True)
    return image.reduceRegions(collection=features, reducer=reducer, scale=config.scale, crs=config.crs, tileScale=4).getInfo()['features']


def parse_batch(features, rows, width):
    """match reducer values to the requested observations and output names."""
    properties = {int(f['properties']['row_id']): f['properties'] for f in features}
    if len(properties) != len(features) or set(properties) != set(rows.row_id):
        raise ValueError('Earth Engine returned incomplete or duplicate observation IDs.')

    parsed = {}
    for row in rows.itertuples(index=False):
        values = properties[int(row.row_id)]
        if int(values['Km']) != row.Km:
            raise ValueError('Earth Engine Km differs from the requested observation.')
        result = {}

        for column in feature_columns(width):
            index, stat, _ = column.split('_')
            value = values.get(f'{index}_{"stdDev" if stat == "std" else "mean"}')
            if value is not None and (not np.isfinite(value) or (stat == 'std' and value < 0)):
                raise ValueError(f'Invalid {index} {stat} result.')
            result[column] = np.nan if value is None else value

        parsed[int(row.row_id)] = result

    return parsed


def fill_temporal_gaps(frame, columns):
    """retrospective nearest month within Km/attribute. ties use the earlier month."""
    filled = frame.copy()

    for _, group in frame.groupby('Km', sort=False):
        ordered = group.sort_values(['Year', 'Month'])
        calendar = ordered.Year * 12 + ordered.Month
        for column in columns:
            values = pd.Series(ordered[column].to_numpy(dtype=float), index=calendar)
            values = values.interpolate(method='nearest').bfill().ffill()
            filled.loc[ordered.index, column] = values.to_numpy()

    return filled


def retry_request(function, attempts):
    """retry an Earth Engine request with a short exponential delay."""
    for attempt in range(attempts):
        try:
            return function()
        except Exception:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2 ** attempt, 8))


def run_offset_extraction(config):
    """extract and save spectral tables."""
    if not config.offsets or set(config.offsets) - {500, 1000} or len(set(config.offsets)) != len(config.offsets):
        raise ValueError('Select offset 500 and/or 1000 once.')
    if config.batch_size <= 0 or config.retries <= 0:
        raise ValueError('Batch size and retries must be positive.')

    rows, geometries = load_offset_inputs(config)
    initialize_earth_engine(config.credentials_path, config.ee_project, interactive=False)
    study_area = create_road_features(rows.drop_duplicates('Km'), geometries[1000]).geometry().bounds(maxError=1)
    landsat = LandsatConfig(crs=config.crs, strict_quality=True)
    results = {width: rows[KEYS].assign(**{column: np.nan for column in feature_columns(width)}) for width in config.offsets}

    for (year, month), group in rows.groupby(['Year', 'Month'], sort=True):
        print(f'{year}-{month:02d}: {len(group)} observations', flush=True)
        composite = retry_request(lambda: get_monthly_composite(year, month, study_area, landsat), config.retries)
        if composite is None:
            continue

        image = compute_all_indices(composite)
        for width in config.offsets:
            for start in range(0, len(group), config.batch_size):
                batch = group.iloc[start:start + config.batch_size]
                features = create_road_features(batch, geometries[width])
                response = retry_request(lambda: extract_indices_stats(image, features, landsat), config.retries)

                for row_id, values in parse_batch(response, batch, width).items():
                    for column, value in values.items():
                        results[width].at[row_id, column] = value

    output_dir = resolve_project_path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for width, raw in results.items():
        final = fill_temporal_gaps(raw, feature_columns(width))
        if not np.isfinite(final[feature_columns(width)].to_numpy()).all():
            raise ValueError(f'Some {width} m attributes have no valid temporal source.')

        suffix = '500m' if width == 500 else '1km'
        path = output_dir / f'DataCapybaraSpectral_{suffix}.csv'
        temporary = path.with_suffix('.csv.tmp')
        final.to_csv(temporary, index=False)
        temporary.replace(path)
        paths[width] = path
        print(f'Saved {len(final)} observations: {path}')

    return paths
