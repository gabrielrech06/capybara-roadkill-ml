#!/usr/bin/env python3
# build the road offsets for landsat indices extraction.

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.ops import substring

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.config import resolve_project_path
from roadkill_ml.data import filter_analysis_period

METRIC_CRS = "EPSG:31982"
DEFAULT_ROAD_PATH = "assets/road_axis_br471_snv_202507a.geojson"


def reproject(geometry, source_crs, target_crs):
    """transform coordinates with explicit longitude/easting first."""
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)

    def coordinates(x, y):
        return transformer.transform(x.tolist(), y.tolist())

    return shapely.transform(geometry, coordinates, interleaved=False)


def make_corridor(segment, width_m):
    """clip a round distance envelope at both transverse endpoint planes."""
    polygon = shapely.buffer(segment, width_m, cap_style="round", join_style="round", quad_segs=32)
    coords = np.asarray(segment.coords)
    reach = 10 * (segment.length + 2 * width_m + 1)

    for sequence in (coords, coords[::-1]):
        endpoint = sequence[0]
        neighbor = next(p for p in sequence[1:] if np.linalg.norm(p - endpoint) > 0)
        inward = neighbor - endpoint
        inward = inward / np.linalg.norm(inward)
        normal = np.array([-inward[1], inward[0]])
        half_plane = Polygon([
            endpoint - normal * reach, endpoint + normal * reach,
            endpoint + normal * reach + inward * 2 * reach,
            endpoint - normal * reach + inward * 2 * reach,
        ])
        polygon = polygon.intersection(half_plane)
    return polygon


def build_road_offsets(df, road_path):
    """build the offset with CSV-anchored [k, k+1) units on the full DNIT axis."""
    document = json.loads(Path(road_path).read_text(encoding="utf-8"))
    sources = [f for f in document["features"] if f["properties"].get("vl_codigo") == "471BRS0230"]
    if len(sources) != 1:
        raise ValueError("Expected one DNIT axis for SNV code 471BRS0230.")

    source = sources[0]
    axis = shape(source["geometry"])
    if axis.geom_type == "MultiLineString" and len(axis.geoms) == 1:
        axis = axis.geoms[0]
    source_crs = document.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    axis = reproject(axis, source_crs, METRIC_CRS)
    if axis.geom_type != "LineString" or axis.is_empty or not axis.is_valid or not axis.is_simple:
        raise ValueError("The road axis must be one continuous, valid, simple LineString.")

    references = df[["Km", "Longitude", "Latitude"]].drop_duplicates().sort_values("Km")
    if references.empty or references["Km"].duplicated().any():
        raise ValueError("Each Km must have exactly one representative coordinate.")

    stations = {}
    for row in references.itertuples(index=False):
        if not np.isfinite([row.Longitude, row.Latitude]).all():
            raise ValueError(f"Non-finite coordinate for Km {row.Km}.")

        point = reproject(Point(row.Longitude, row.Latitude), "EPSG:4326", METRIC_CRS)
        if point.distance(axis) > 50:
            raise ValueError(f"Km {row.Km} is more than 50 m from the DNIT axis.")

        stations[int(row.Km)] = axis.project(point)

    if any(b <= a for a, b in zip(list(stations.values()), list(stations.values())[1:])):
        raise ValueError("Km references must increase along the DNIT axis.")

    kms = sorted(stations)
    for km in kms:
        if km + 1 in stations:
            continue
        if km == 541 and 543 in stations:
            stations[542] = (stations[541] + stations[543]) / 2
        elif km == 543:
            stations[544] = stations[543] + 1000
        else:
            raise ValueError(f"No end boundary available for Km {km}.")

    if max(stations.values()) > axis.length:
        raise ValueError("The DNIT axis does not cover the terminal boundary.")

    collections = {width: {"type": "FeatureCollection", "features": []} for width in (500, 1000)}
    for km in kms:
        segment = substring(axis, stations[km], stations[km + 1])
        polygons = {width: make_corridor(segment, width) for width in collections}

        if any(p.is_empty or not p.is_valid or p.geom_type not in ("Polygon", "MultiPolygon") for p in polygons.values()):
            raise ValueError(f"Invalid sampling corridor for Km {km}.")
        if polygons[500].difference(polygons[1000]).area > 0.01:
            raise ValueError(f"The 500 m corridor is not contained in the 1,000 m corridor for Km {km}.")

        for width, polygon in polygons.items():
            collections[width]["features"].append({
                "type": "Feature", "id": str(km),
                "properties": {
                    "Km": km, "km_start": km, "km_end": km + 1,
                    "offset_m": width, "length_m": segment.length, "area_m2": polygon.area,
                    "road_code": "471BRS0230", "road_version": source["properties"]["versao_snv"],
                    "boundary_method": "interpolated_542" if km == 541 else "axis_plus_1000m_544" if km == 543 else "csv_projected",
                },
                "geometry": mapping(reproject(polygon, METRIC_CRS, "EPSG:4326")),
            })
    return collections


def main():
    parser = argparse.ArgumentParser(description="build road offsets for landsat extraction.")
    parser.add_argument("--input-csv", default="data/DataGeoreferencedGroupHydrochoerosRoadkill_Taim.csv")
    parser.add_argument("--road-path", default=DEFAULT_ROAD_PATH)
    parser.add_argument("--output-dir", default="data/road_offsets")
    args = parser.parse_args()

    try:
        frame = filter_analysis_period(pd.read_csv(resolve_project_path(args.input_csv), float_precision="round_trip"))
        collections = build_road_offsets(frame, resolve_project_path(args.road_path))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Geometry construction stopped: {exc}\n")

    output = resolve_project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for width, collection in collections.items():
        path = output / f"offsets_{width}m.geojson"
        temporary = path.with_suffix(".geojson.tmp")
        temporary.write_text(json.dumps(collection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(f"Saved {len(collection['features'])} corridors at {width} m per side: {path}")


if __name__ == "__main__":
    main()
