"""Administrative boundary acquisition, validation, and management for LandWatch AI.

Supports downloading verified ADM2 district boundaries from geoBoundaries (or importing
local GeoJSON/Shapefile boundaries), validating geometry & CRS (EPSG:4326), verifying
district identity (e.g., Lahore District ~1,772 km2 vs Lahore Division ~16,104 km2),
and recording provenance metadata.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import requests
import yaml
from pyproj import Geod
from shapely.geometry import shape, mapping
from shapely.validation import make_valid, explain_validity

logger = logging.getLogger(__name__)

GEOBOUNDARIES_API_URL = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/{adm}/"


@dataclass
class BoundaryValidationResult:
    """Result of validating an administrative boundary polygon."""

    is_valid: bool
    feature_count: int
    crs: str
    geodesic_area_km2: float
    projected_area_km2: float
    bounds_wgs84: list[float]
    centroid_lat_lon: list[float]
    geometry_types: list[str]
    was_repaired: bool
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_cities_config(config_path: str | Path = "config/cities.yaml") -> dict[str, Any]:
    """Load multi-city study area configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Cities config not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_city_config(
    city_id: Optional[str] = None, config_path: str | Path = "config/cities.yaml"
) -> dict[str, Any]:
    """Return configuration dict for a specific city (or the default city)."""
    cfg = load_cities_config(config_path)
    target = city_id or cfg.get("default_city", "lahore_district")
    cities = cfg.get("cities", {})
    if target not in cities:
        raise KeyError(f"City '{target}' not found in {config_path}. Available: {list(cities.keys())}")
    return cities[target]


def _check_coordinates_finite(geom: Any) -> bool:
    """Verify all coordinates in a Shapely geometry are finite and within WGS84 bounds."""
    if geom is None or geom.is_empty:
        return False
    minx, miny, maxx, maxy = geom.bounds
    if not (-180.0 <= minx <= 180.0 and -180.0 <= maxx <= 180.0):
        return False
    if not (-90.0 <= miny <= 90.0 and -90.0 <= maxy <= 90.0):
        return False
    return True


def compute_geodesic_area_km2(geom: Any) -> float:
    """Compute exact geodesic area in square kilometers on WGS84 ellipsoid."""
    geod = Geod(ellps="WGS84")
    area_m2, _ = geod.geometry_area_perimeter(geom)
    return abs(area_m2) / 1_000_000.0


def validate_boundary_gdf(
    gdf: gpd.GeoDataFrame,
    area_crs: str = "EPSG:32643",
    expected_min_km2: Optional[float] = None,
    expected_max_km2: Optional[float] = None,
) -> tuple[gpd.GeoDataFrame, BoundaryValidationResult]:
    """Validate and normalize a GeoDataFrame boundary to EPSG:4326."""
    warnings: list[str] = []
    errors: list[str] = []
    was_repaired = False

    if gdf.empty:
        errors.append("GeoDataFrame contains no features.")
        return gdf, BoundaryValidationResult(
            is_valid=False,
            feature_count=0,
            crs=str(gdf.crs),
            geodesic_area_km2=0.0,
            projected_area_km2=0.0,
            bounds_wgs84=[],
            centroid_lat_lon=[],
            geometry_types=[],
            was_repaired=False,
            warnings=warnings,
            errors=errors,
        )

    if gdf.crs is None:
        warnings.append("Input CRS was None; assuming EPSG:4326.")
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs).upper() != "EPSG:4326":
        warnings.append(f"Reprojecting boundary from {gdf.crs} to EPSG:4326.")
        gdf = gdf.to_crs("EPSG:4326")

    repaired_geoms = []
    for idx, geom in enumerate(gdf.geometry):
        if geom is None or geom.is_empty:
            errors.append(f"Feature {idx} has null or empty geometry.")
            repaired_geoms.append(geom)
            continue
        if not geom.is_valid:
            reason = explain_validity(geom)
            warnings.append(f"Feature {idx} geometry invalid ({reason}); applying make_valid().")
            geom = make_valid(geom)
            was_repaired = True
        if not _check_coordinates_finite(geom):
            errors.append(f"Feature {idx} has out-of-range WGS84 coordinates: {geom.bounds}.")
        repaired_geoms.append(geom)

    gdf = gdf.copy()
    gdf["geometry"] = repaired_geoms

    if errors:
        return gdf, BoundaryValidationResult(
            is_valid=False,
            feature_count=len(gdf),
            crs="EPSG:4326",
            geodesic_area_km2=0.0,
            projected_area_km2=0.0,
            bounds_wgs84=[],
            centroid_lat_lon=[],
            geometry_types=[str(g.geom_type) for g in gdf.geometry if g is not None],
            was_repaired=was_repaired,
            warnings=warnings,
            errors=errors,
        )

    union_geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union
    geodesic_km2 = compute_geodesic_area_km2(union_geom)
    projected_km2 = float(gdf.to_crs(area_crs).geometry.area.sum() / 1_000_000.0)

    if expected_min_km2 is not None and geodesic_km2 < expected_min_km2:
        errors.append(
            f"Boundary area {geodesic_km2:.2f} km2 is smaller than expected minimum {expected_min_km2:.2f} km2."
        )
    if expected_max_km2 is not None and geodesic_km2 > expected_max_km2:
        errors.append(
            f"Boundary area {geodesic_km2:.2f} km2 exceeds expected maximum {expected_max_km2:.2f} km2 "
            "(check if this is a Division/Province instead of a District)."
        )

    centroid = union_geom.centroid
    bounds = [float(x) for x in union_geom.bounds]

    return gdf, BoundaryValidationResult(
        is_valid=len(errors) == 0,
        feature_count=len(gdf),
        crs="EPSG:4326",
        geodesic_area_km2=round(geodesic_km2, 4),
        projected_area_km2=round(projected_km2, 4),
        bounds_wgs84=bounds,
        centroid_lat_lon=[round(centroid.y, 6), round(centroid.x, 6)],
        geometry_types=sorted({str(g.geom_type) for g in gdf.geometry}),
        was_repaired=was_repaired,
        warnings=warnings,
        errors=errors,
    )


def fetch_geoboundaries_district(
    iso_code: str = "PAK",
    adm_level: str = "ADM2",
    district_name: str = "Lahore",
    output_geojson: str | Path = "data/boundaries/lahore_district.geojson",
    output_metadata: str | Path = "data/boundaries/lahore_district.metadata.json",
    area_crs: str = "EPSG:32643",
    expected_min_km2: float = 1200.0,
    expected_max_km2: float = 2500.0,
    timeout: int = 30,
) -> BoundaryValidationResult:
    """Download and validate an administrative district boundary from geoBoundaries."""
    api_url = GEOBOUNDARIES_API_URL.format(iso=iso_code.upper(), adm=adm_level.upper())
    logger.info("Querying geoBoundaries API: %s", api_url)
    resp = requests.get(api_url, timeout=timeout)
    resp.raise_for_status()
    meta = resp.json()

    gj_url = meta.get("gjDownloadURL") or meta.get("simplifiedGeometryGeoJSON")
    if not gj_url:
        raise ValueError(f"geoBoundaries response missing gjDownloadURL: {meta}")

    logger.info("Downloading GeoJSON from %s", gj_url)
    gj_resp = requests.get(gj_url, timeout=60)
    gj_resp.raise_for_status()
    gj_data = gj_resp.json()

    features = gj_data.get("features", [])
    matched = [
        feat
        for feat in features
        if district_name.lower() in str(feat.get("properties", {}).get("shapeName", "")).lower()
    ]
    if not matched:
        available = [f.get("properties", {}).get("shapeName") for f in features[:15]]
        raise ValueError(
            f"District '{district_name}' not found in geoBoundaries {iso_code} {adm_level}. "
            f"Sample names: {available}"
        )

    # Prefer exact match if multiple
    exact = [
        feat
        for feat in matched
        if str(feat.get("properties", {}).get("shapeName", "")).strip().lower() == district_name.lower()
    ]
    selected_features = exact if exact else [matched[0]]

    gdf = gpd.GeoDataFrame.from_features(selected_features, crs="EPSG:4326")
    gdf, validation = validate_boundary_gdf(
        gdf,
        area_crs=area_crs,
        expected_min_km2=expected_min_km2,
        expected_max_km2=expected_max_km2,
    )
    if not validation.is_valid:
        raise ValueError(f"Boundary validation failed: {validation.errors}")

    out_gj = Path(output_geojson)
    out_gj.parent.mkdir(parents=True, exist_ok=True)
    # Dissolve to single clean feature if needed and write standard GeoJSON
    feature_collection = {
        "type": "FeatureCollection",
        "name": f"{district_name} District",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": f"{district_name} District",
                    "shapeName": selected_features[0].get("properties", {}).get("shapeName", district_name),
                    "shapeISO": selected_features[0].get("properties", {}).get("shapeISO", ""),
                    "shapeID": selected_features[0].get("properties", {}).get("shapeID", ""),
                    "shapeGroup": selected_features[0].get("properties", {}).get("shapeGroup", iso_code),
                    "shapeType": selected_features[0].get("properties", {}).get("shapeType", adm_level),
                    "geodesic_area_km2": validation.geodesic_area_km2,
                },
                "geometry": mapping(
                    gdf.geometry.union_all()
                    if hasattr(gdf.geometry, "union_all")
                    else gdf.geometry.unary_union
                ),
            }
        ],
    }
    with out_gj.open("w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2)

    out_meta = Path(output_metadata)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    metadata_doc = {
        "study_area": f"{district_name} District",
        "admin_level": adm_level,
        "country_iso": iso_code,
        "source": "geoBoundaries (gbOpen)",
        "api_url": api_url,
        "download_url": gj_url,
        "boundary_id": meta.get("boundaryID"),
        "boundary_source": meta.get("boundarySource"),
        "boundary_source_url": meta.get("boundarySourceURL"),
        "license": meta.get("boundaryLicense"),
        "license_detail": meta.get("licenseDetail"),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "stored_crs": "EPSG:4326",
        "area_crs": area_crs,
        "validation": validation.to_dict(),
        "notes": (
            "Verified as Lahore District (ADM2, ~1,772 km2) rather than Lahore Division (ADM1, ~16,104 km2)."
            if district_name.lower() == "lahore"
            else ""
        ),
    }
    with out_meta.open("w", encoding="utf-8") as f:
        json.dump(metadata_doc, f, indent=2)

    return validation


def import_local_boundary(
    input_path: str | Path,
    output_geojson: str | Path,
    output_metadata: str | Path,
    study_area_name: str,
    source_description: str = "User-supplied administrative boundary",
    license_info: str = "Verify source license",
    area_crs: str = "EPSG:32643",
) -> BoundaryValidationResult:
    """Import, validate, and normalize a local GeoJSON/Shapefile boundary to EPSG:4326."""
    gdf = gpd.read_file(input_path)
    gdf, validation = validate_boundary_gdf(gdf, area_crs=area_crs)
    if not validation.is_valid:
        raise ValueError(f"Imported boundary validation failed: {validation.errors}")

    out_gj = Path(output_geojson)
    out_gj.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_gj, driver="GeoJSON")

    out_meta = Path(output_metadata)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    metadata_doc = {
        "study_area": study_area_name,
        "source": source_description,
        "original_file": str(input_path),
        "license": license_info,
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "stored_crs": "EPSG:4326",
        "area_crs": area_crs,
        "validation": validation.to_dict(),
    }
    with out_meta.open("w", encoding="utf-8") as f:
        json.dump(metadata_doc, f, indent=2)

    return validation


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = fetch_geoboundaries_district()
    print(json.dumps(res.to_dict(), indent=2))
