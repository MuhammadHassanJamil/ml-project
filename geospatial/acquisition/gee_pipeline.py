"""Google Earth Engine Sentinel-2 Surface Reflectance acquisition pipeline.

Uses:
- COPERNICUS/S2_SR_HARMONIZED
- GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED (cloud & cloud-shadow masking)

Requires authenticated Google Earth Engine credentials (via `earthengine authenticate`
or service account in GEE_SERVICE_ACCOUNT / GEE_PRIVATE_KEY_FILE + GEE_PROJECT_ID).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import requests

from geospatial.boundaries.boundary_manager import get_city_config
from geospatial.preprocessing.raster_utils import (
    SENTINEL2_BAND_ORDER,
    SENTINEL2_NATIVE_RESOLUTION_M,
    inspect_raster_coverage,
)

logger = logging.getLogger(__name__)


class GEECredentialsError(RuntimeError):
    """Raised when Google Earth Engine is not authenticated or configured."""


def initialize_gee(project_id: Optional[str] = None) -> Any:
    """Initialize Google Earth Engine using environment credentials or local auth."""
    try:
        import ee
    except ImportError as exc:
        raise ImportError("earthengine-api is not installed. Run `pip install earthengine-api`.") from exc

    proj = project_id or os.getenv("GEE_PROJECT_ID") or None
    service_account = os.getenv("GEE_SERVICE_ACCOUNT")
    key_file = os.getenv("GEE_PRIVATE_KEY_FILE")

    try:
        if service_account and key_file:
            credentials = ee.ServiceAccountCredentials(service_account, key_file)
            ee.Initialize(credentials=credentials, project=proj)
        elif proj:
            ee.Initialize(project=proj)
        else:
            ee.Initialize()
        return ee
    except Exception as exc:
        raise GEECredentialsError(
            "Google Earth Engine initialization failed. To run live GEE acquisition, "
            "either run `earthengine authenticate` and set GEE_PROJECT_ID in .env, or "
            "configure GEE_SERVICE_ACCOUNT and GEE_PRIVATE_KEY_FILE. "
            f"Underlying error: {exc}"
        ) from exc


def build_s2_composite_metadata(
    study_area_id: str,
    year: int,
    start_date: str,
    end_date: str,
    scene_count: int,
    acquisition_dates: list[str],
    output_tif: Path,
    cloud_threshold: float,
    scale_m: int,
    coverage_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create standardized provenance metadata JSON for a Sentinel-2 composite."""
    return {
        "study_area_id": study_area_id,
        "year": year,
        "sensor": "Sentinel-2 Level-2A Surface Reflectance",
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "cloud_mask_collection": "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED",
        "cloud_score_band": "cs_cdf",
        "cloud_score_threshold": cloud_threshold,
        "seasonal_window": {"start": start_date, "end": end_date},
        "scene_count": scene_count,
        "acquisition_dates": sorted(set(acquisition_dates)),
        "bands": SENTINEL2_BAND_ORDER,
        "native_resolution_m": SENTINEL2_NATIVE_RESOLUTION_M,
        "export_scale_m": scale_m,
        "resampling_note": (
            "B11 and B12 have native 20m spatial resolution; exporting at 10m resamples "
            "them to match 10m bands without adding true 10m spatial detail."
            if scale_m == 10
            else f"Exported at {scale_m}m scale."
        ),
        "output_file": str(output_tif),
        "coverage": coverage_stats or {},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def acquire_sentinel2_composite_gee(
    year: int,
    city_id: str = "lahore_district",
    output_dir: str | Path = "data/satellite",
    scale_m: int = 20,
    cloud_threshold: float = 0.60,
    config_path: str | Path = "config/cities.yaml",
) -> dict[str, Any]:
    """Acquire a cloud-masked seasonal median Sentinel-2 composite via Google Earth Engine.

    Default scale_m=20 keeps exports within GEE synchronous download limits for district-scale
    areas and respects native SWIR resolution; for 10m exports on large districts, use tiled export.
    """
    ee = initialize_gee()
    city = get_city_config(city_id, config_path=config_path)
    boundary_path = Path(city["boundary_path"])
    if not boundary_path.exists():
        raise FileNotFoundError(f"Boundary GeoJSON not found: {boundary_path}")

    gdf = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    geom_json = json.loads(gdf.geometry.to_json())
    features = geom_json["features"]
    ee_geom = ee.Geometry(features[0]["geometry"]) if len(features) == 1 else ee.FeatureCollection(geom_json).geometry()

    win = city["seasonal_window"]
    start_date = f"{year}-{win['start_month_day']}"
    end_date = f"{year}-{win['end_month_day']}"

    # Check if end_date is in the future relative to today
    if datetime.strptime(end_date, "%Y-%m-%d").date() > datetime.now(timezone.utc).date():
        logger.warning("Seasonal window %s to %s is not yet complete.", start_date, end_date)

    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    filtered = s2.filterBounds(ee_geom).filterDate(start_date, end_date)
    scene_count = int(filtered.size().getInfo())
    if scene_count == 0:
        raise ValueError(
            f"No Sentinel-2 scenes found for {city_id} in window {start_date} to {end_date}. "
            "Skipping output generation per data integrity policy."
        )

    dates_list = (
        filtered.aggregate_array("system:time_start")
        .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
        .getInfo()
    )

    linked = filtered.linkCollection(cs_plus, ["cs_cdf"])

    def mask_clouds(img: Any) -> Any:
        clear = img.select("cs_cdf").gte(cloud_threshold)
        return img.updateMask(clear).select(SENTINEL2_BAND_ORDER).divide(10000.0)

    composite = linked.map(mask_clouds).median().clip(ee_geom)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = city_id.replace("_district", "")
    out_tif = out_dir / f"{prefix}_{year}.tif"
    out_meta = out_dir / f"{prefix}_{year}.metadata.json"

    download_url = composite.getDownloadURL(
        {
            "name": f"{prefix}_{year}",
            "bands": SENTINEL2_BAND_ORDER,
            "region": ee_geom,
            "scale": scale_m,
            "crs": city.get("area_crs", "EPSG:32643"),
            "format": "GEO_TIFF",
        }
    )

    resp = requests.get(download_url, timeout=180)
    resp.raise_for_status()
    out_tif.write_bytes(resp.content)

    coverage = inspect_raster_coverage(out_tif)
    metadata = build_s2_composite_metadata(
        study_area_id=city_id,
        year=year,
        start_date=start_date,
        end_date=end_date,
        scene_count=scene_count,
        acquisition_dates=dates_list,
        output_tif=out_tif,
        cloud_threshold=cloud_threshold,
        scale_m=scale_m,
        coverage_stats=coverage,
    )
    out_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
