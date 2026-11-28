"""Open Sentinel-2 Level-2A STAC & Copernicus Data Space acquisition pipeline.

Supports two credential-free / low-bandwidth pathways:
1. Element84 Earth Search STAC (`https://earth-search.aws.element84.com/v1/search`,
   collection `sentinel-2-l2a`) using HTTP range-request Cloud-Optimized GeoTIFF (COG)
   reads clipped to the exact district bounding box, with Sentinel-2 SCL
   (Scene Classification Layer) cloud & cloud-shadow masking and median compositing.
2. Copernicus Data Space Ecosystem (CDSE) OData/STAC search & OAuth2 token helper.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import shape

from geospatial.boundaries.boundary_manager import get_city_config
from geospatial.preprocessing.raster_utils import (
    SENTINEL2_BAND_ORDER,
    SENTINEL2_NATIVE_RESOLUTION_M,
    clip_raster_to_boundary,
    inspect_raster_coverage,
)

logger = logging.getLogger(__name__)

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
CDSE_STAC_SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/stac/search"
CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"

# Mapping from Sentinel-2 band names to Earth Search STAC asset keys
EARTH_SEARCH_ASSET_MAP = {
    "B2": "blue",
    "B3": "green",
    "B4": "red",
    "B8": "nir",
    "B11": "swir16",
    "B12": "swir22",
    "SCL": "scl",
}

# Sentinel-2 SCL classes to mask out:
# 0=No Data, 1=Saturated/Defective, 3=Cloud Shadows, 8=Cloud Medium Prob,
# 9=Cloud High Prob, 10=Thin Cirrus
SCL_INVALID_CLASSES = {0, 1, 3, 8, 9, 10}


def search_open_sentinel2_stac(
    year: int,
    city_id: str = "lahore_district",
    max_cloud_cover: float = 25.0,
    config_path: str | Path = "config/cities.yaml",
    limit: int = 50,
) -> dict[str, Any]:
    """Search Element84 Earth Search STAC for open Sentinel-2 L2A COGs."""
    import requests

    city = get_city_config(city_id, config_path=config_path)
    gj = json.loads(Path(city["boundary_path"]).read_text(encoding="utf-8"))
    geom = shape(gj["features"][0]["geometry"])
    minx, miny, maxx, maxy = [float(v) for v in geom.bounds]

    win = city["seasonal_window"]
    start_dt = f"{year}-{win['start_month_day']}T00:00:00Z"
    end_dt = f"{year}-{win['end_month_day']}T23:59:59Z"

    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [minx, miny, maxx, maxy],
        "datetime": f"{start_dt}/{end_dt}",
        "limit": limit,
        "query": {"eo:cloud_cover": {"lte": max_cloud_cover}},
    }
    resp = requests.post(EARTH_SEARCH_STAC_URL, json=payload, timeout=30)
    resp.raise_for_status()
    features = resp.json().get("features", [])
    return {
        "study_area_id": city_id,
        "year": year,
        "window": f"{start_dt} to {end_dt}",
        "scene_count": len(features),
        "features": features,
    }


def acquire_sentinel2_composite_stac(
    year: int,
    city_id: str = "lahore_district",
    output_dir: str | Path = "data/satellite",
    target_resolution_m: int = 60,
    max_cloud_cover: float = 20.0,
    max_scenes: int = 8,
    config_path: str | Path = "config/cities.yaml",
) -> dict[str, Any]:
    """Build a cloud-masked seasonal median Sentinel-2 L2A composite via open COG STAC.

    Uses HTTP range requests (GDAL /vsicurl/) to read only the district bounding box at
    `target_resolution_m`, masks clouds/shadows using the Sentinel-2 SCL band, computes a
    pixel-wise median composite, clips to the verified district boundary, and writes a
    GeoTIFF + metadata JSON.
    """
    city = get_city_config(city_id, config_path=config_path)
    boundary_path = Path(city["boundary_path"])
    if not boundary_path.exists():
        raise FileNotFoundError(f"Boundary GeoJSON missing: {boundary_path}")

    search_res = search_open_sentinel2_stac(
        year=year,
        city_id=city_id,
        max_cloud_cover=max_cloud_cover,
        config_path=config_path,
        limit=50,
    )
    features = search_res["features"]
    if not features:
        raise ValueError(
            f"No Sentinel-2 L2A scenes found for {city_id} in {search_res['window']} "
            f"with cloud cover <= {max_cloud_cover}%."
        )

    # Sort by lowest cloud cover and take up to max_scenes covering the area
    features = sorted(features, key=lambda f: f.get("properties", {}).get("eo:cloud_cover", 100.0))
    selected = features[:max_scenes]

    area_crs = city.get("area_crs", "EPSG:32643")
    gdf = gpd.read_file(boundary_path).to_crs(area_crs)
    minx, miny, maxx, maxy = [float(v) for v in gdf.total_bounds]

    width = max(1, int(np.ceil((maxx - minx) / target_resolution_m)))
    height = max(1, int(np.ceil((maxy - miny) / target_resolution_m)))
    dst_transform = rasterio.transform.from_origin(minx, maxy, target_resolution_m, target_resolution_m)

    n_bands = len(SENTINEL2_BAND_ORDER)
    stack = np.full((len(selected), n_bands, height, width), np.nan, dtype=np.float32)
    acq_dates: list[str] = []
    scene_ids: list[str] = []

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_HTTP_TIMEOUT="60",
        VSI_CACHE="TRUE",
    ):
        for s_idx, feat in enumerate(selected):
            assets = feat.get("assets", {})
            if "scl" not in assets or any(EARTH_SEARCH_ASSET_MAP[b] not in assets for b in SENTINEL2_BAND_ORDER):
                continue

            try:
                # Read and reproject SCL mask onto destination grid
                scl_arr = np.zeros((height, width), dtype=np.uint8)
                with rasterio.open(assets["scl"]["href"]) as scl_src:
                    reproject(
                        source=rasterio.band(scl_src, 1),
                        destination=scl_arr,
                        src_transform=scl_src.transform,
                        src_crs=scl_src.crs,
                        dst_transform=dst_transform,
                        dst_crs=area_crs,
                        resampling=Resampling.nearest,
                    )
                clear_mask = ~np.isin(scl_arr, list(SCL_INVALID_CLASSES))

                scene_bands = np.full((n_bands, height, width), np.nan, dtype=np.float32)
                ov_level = 2 if target_resolution_m >= 80 else (1 if target_resolution_m >= 40 else None)

                for b_idx, band_name in enumerate(SENTINEL2_BAND_ORDER):
                    href = assets[EARTH_SEARCH_ASSET_MAP[band_name]]["href"]
                    band_arr = np.zeros((height, width), dtype=np.float32)
                    open_kwargs = {"overview_level": ov_level} if (ov_level is not None and band_name in ("B2", "B3", "B4", "B8")) else {}
                    with rasterio.open(href, **open_kwargs) as b_src:
                        reproject(
                            source=rasterio.band(b_src, 1),
                            destination=band_arr,
                            src_transform=b_src.transform,
                            src_crs=b_src.crs,
                            dst_transform=dst_transform,
                            dst_crs=area_crs,
                            resampling=Resampling.bilinear,
                        )
                    refl = band_arr / 10000.0
                    valid = clear_mask & (band_arr > 0)
                    scene_bands[b_idx] = np.where(valid, np.clip(refl, 0.0, 1.0), np.nan)

                stack[s_idx] = scene_bands
                acq_dates.append(str(feat.get("properties", {}).get("datetime", ""))[:10])
                scene_ids.append(str(feat.get("id", "")))
            except Exception as exc:
                logger.warning("Skipping scene %s due to read/reproject error: %s", feat.get("id"), exc)
                continue

    if not scene_ids:
        raise RuntimeError(f"All {len(selected)} selected scenes failed to read for {city_id} {year}.")

    with np.errstate(all="ignore"):
        median_comp = np.nanmedian(stack, axis=0).astype(np.float32)
    median_comp = np.where(np.isnan(median_comp), -9999.0, median_comp)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = city_id.replace("_district", "")
    raw_tif = out_dir / f"{prefix}_{year}_unclipped.tif"
    final_tif = out_dir / f"{prefix}_{year}.tif"
    meta_json_path = out_dir / f"{prefix}_{year}.metadata.json"

    with rasterio.open(
        raw_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_bands,
        dtype="float32",
        crs=area_crs,
        transform=dst_transform,
        nodata=-9999.0,
        compress="deflate",
    ) as dst:
        dst.write(median_comp)
        dst.descriptions = tuple(SENTINEL2_BAND_ORDER)

    clip_raster_to_boundary(raw_tif, boundary_path, final_tif, nodata_value=-9999.0)
    raw_tif.unlink(missing_ok=True)

    coverage = inspect_raster_coverage(final_tif)
    metadata = {
        "study_area_id": city_id,
        "year": year,
        "sensor": "Sentinel-2 Level-2A Surface Reflectance",
        "collection": "Element84 Earth Search STAC (sentinel-2-l2a COGs)",
        "cloud_mask_method": "Sentinel-2 Scene Classification Layer (SCL classes 0,1,3,8,9,10 masked)",
        "seasonal_window": search_res["window"],
        "scene_count": len(scene_ids),
        "scene_ids": scene_ids,
        "acquisition_dates": sorted(set(acq_dates)),
        "bands": SENTINEL2_BAND_ORDER,
        "native_resolution_m": SENTINEL2_NATIVE_RESOLUTION_M,
        "export_scale_m": target_resolution_m,
        "resampling_note": (
            f"Exported at {target_resolution_m}m grid; B11 and B12 have native 20m resolution."
        ),
        "output_file": str(final_tif),
        "coverage": coverage,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def get_cdse_access_token() -> str:
    """Obtain a Copernicus Data Space OAuth2 access token from environment variables."""
    import requests

    client_id = os.getenv("CDSE_CLIENT_ID")
    client_secret = os.getenv("CDSE_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError(
            "CDSE_CLIENT_ID and CDSE_CLIENT_SECRET must be set in .env to download from Copernicus Data Space."
        )
    resp = requests.post(
        CDSE_TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]
