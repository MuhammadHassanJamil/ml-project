"""Raster preprocessing utilities for LandWatch AI.

Handles:
- Clipping GeoTIFFs to an administrative boundary (preserving CRS & geotransform)
- Aligning multi-year rasters onto an identical pixel grid & CRS for pixel-by-pixel comparison
- Computing missing-data / NoData statistics
- Explicit band metadata tracking (e.g., B11/B12 native 20m resampled to 10m)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject


SENTINEL2_BAND_ORDER = ["B2", "B3", "B4", "B8", "B11", "B12"]
SENTINEL2_NATIVE_RESOLUTION_M = {
    "B2": 10,
    "B3": 10,
    "B4": 10,
    "B8": 10,
    "B11": 20,
    "B12": 20,
}


def clip_raster_to_boundary(
    raster_path: str | Path,
    boundary_geojson: str | Path,
    output_path: str | Path,
    nodata_value: float = -9999.0,
) -> dict[str, Any]:
    """Clip a GeoTIFF to a GeoJSON boundary polygon while preserving CRS and geotransform."""
    boundary_gdf = gpd.read_file(boundary_geojson)
    with rasterio.open(raster_path) as src:
        if boundary_gdf.crs != src.crs:
            boundary_gdf = boundary_gdf.to_crs(src.crs)
        geometries = [geom for geom in boundary_gdf.geometry if geom is not None and not geom.is_empty]
        out_image, out_transform = rio_mask(
            src,
            geometries,
            crop=True,
            nodata=nodata_value,
            filled=True,
        )
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "nodata": nodata_value,
                "compress": "deflate",
            }
        )
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **out_meta) as dst:
            dst.write(out_image)
            if src.descriptions:
                dst.descriptions = src.descriptions

    valid_pixels = int(np.sum(out_image[0] != nodata_value))
    total_pixels = int(out_image.shape[1] * out_image.shape[2])
    return {
        "output_path": str(out_path),
        "crs": str(out_meta["crs"]),
        "width": out_meta["width"],
        "height": out_meta["height"],
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
        "missing_fraction": round(1.0 - (valid_pixels / max(total_pixels, 1)), 6),
    }


def align_raster_to_reference(
    source_path: str | Path,
    reference_path: str | Path,
    output_path: str | Path,
    resampling: Resampling = Resampling.nearest,
) -> dict[str, Any]:
    """Reproject and resample source_path to match reference_path's exact CRS, transform, and shape."""
    with rasterio.open(reference_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height

    with rasterio.open(source_path) as src:
        dst_meta = src.meta.copy()
        dst_meta.update(
            {
                "crs": ref_crs,
                "transform": ref_transform,
                "width": ref_width,
                "height": ref_height,
                "compress": "deflate",
            }
        )
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **dst_meta) as dst:
            for band_idx in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_idx),
                    destination=rasterio.band(dst, band_idx),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=resampling,
                )
            if src.descriptions:
                dst.descriptions = src.descriptions

    return {
        "aligned_path": str(out_path),
        "crs": str(ref_crs),
        "width": ref_width,
        "height": ref_height,
    }


def inspect_raster_coverage(raster_path: str | Path) -> dict[str, Any]:
    """Return spatial metadata, CRS, band descriptions, and missing-data statistics."""
    with rasterio.open(raster_path) as src:
        band1 = src.read(1)
        nodata = src.nodata
        if nodata is not None and not np.isnan(nodata):
            invalid_mask = (band1 == nodata) | np.isnan(band1)
        else:
            invalid_mask = np.isnan(band1)
        total = int(band1.size)
        missing = int(np.sum(invalid_mask))
        return {
            "path": str(raster_path),
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "descriptions": list(src.descriptions),
            "bounds": [float(x) for x in src.bounds],
            "transform": list(src.transform)[:6],
            "nodata": nodata,
            "total_pixels": total,
            "valid_pixels": total - missing,
            "missing_pixels": missing,
            "missing_percent": round(100.0 * missing / max(total, 1), 3),
        }
