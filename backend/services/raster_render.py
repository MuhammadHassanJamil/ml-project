"""Render GeoTIFF classification/change/satellite rasters to PNG overlays with WGS84 bounds."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.windows import Window

from geospatial.indices.spectral_indices import compute_all_indices
from ml.models.vit_landcover import ID2LABEL

CLASS_COLORS_RGBA = {
    0: (239, 68, 68, 215),     # Built-up: Crisp Red
    1: (234, 179, 8, 165),     # Agricultural land: Warm Gold
    2: (16, 185, 129, 200),    # Vegetation: Emerald Green
    3: (168, 162, 158, 150),   # Bare land: Sand Gray
    4: (56, 189, 248, 225),    # Water: Bright Cyan Blue
}

CHANGE_COLORS_RGBA = {
    0: (0, 0, 0, 0),           # Unchanged: transparent
    1: (100, 116, 139, 90),    # Existing Built-up: Subtle Slate
    2: (249, 115, 22, 235),    # Agri -> Built-up: Bright Orange
    3: (239, 68, 68, 235),     # Veg -> Built-up: Bright Red
    4: (236, 72, 153, 235),    # Bare -> Built-up: Pink
    5: (168, 85, 247, 235),    # Water -> Built-up: Purple
    6: (0, 0, 0, 0),           # Other non-urban change: transparent so expansion pops
    7: (148, 163, 184, 70),    # Uncertain: Subtle Muted Gray
}


def render_categorical_raster_png(
    raster_path: str | Path,
    output_png: str | Path,
    palette: dict[int, tuple[int, int, int, int]],
) -> dict[str, Any]:
    """Render a uint8 categorical GeoTIFF to a transparent RGBA PNG and return WGS84 bounds."""
    with rasterio.open(raster_path) as src:
        arr = src.read(1)
        h, w = arr.shape
        bounds = src.bounds
        if src.crs and str(src.crs).upper() != "EPSG:4326":
            transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            lon_min, lat_min = transformer.transform(bounds.left, bounds.bottom)
            lon_max, lat_max = transformer.transform(bounds.right, bounds.top)
        else:
            lon_min, lat_min, lon_max, lat_max = bounds.left, bounds.bottom, bounds.right, bounds.top

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for class_id, color in palette.items():
        mask = arr == class_id
        if np.any(mask):
            rgba[mask] = color

    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgba, mode="RGBA")
    max_dim = 1200
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.NEAREST)
    img.save(out, optimize=True)

    return {
        "png_path": str(out),
        "bounds_leaflet": [[float(lat_min), float(lon_min)], [float(lat_max), float(lon_max)]],
        "width": w,
        "height": h,
    }


def _read_satellite_patch_rgb_and_indices(
    sat_source: str,
    lat: float,
    lon: float,
    window_px: int = 128,
) -> dict[str, Any] | None:
    """Read a centered RGB + spectral-index window around (lat, lon) from local or HF COG."""
    env_opts = (
        {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MAX_RETRY": "5",
            "GDAL_HTTP_RETRY_DELAY": "1",
            "GDAL_HTTP_TIMEOUT": "60",
            "VSI_CACHE": "TRUE",
            "VSI_CACHE_SIZE": "67108864",
            "CPL_VSIL_CURL_CACHE_SIZE": "67108864",
        }
        if sat_source.startswith("http")
        else {}
    )
    half = window_px // 2
    with rasterio.Env(**env_opts):
        with rasterio.open(sat_source) as src:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x, y = transformer.transform(lon, lat)
            row, col = src.index(x, y)
            if row < 0 or row >= src.height or col < 0 or col >= src.width:
                return None

            r0 = max(0, row - half)
            c0 = max(0, col - half)
            h_win = min(window_px, src.height - r0)
            w_win = min(window_px, src.width - c0)
            win = Window(c0, r0, w_win, h_win)
            # Bands: 1=B2(Blue), 2=B3(Green), 3=B4(Red), 4=B8(NIR), 5=B11(SWIR1)
            patch = src.read([1, 2, 3, 4, 5], window=win).astype(np.float32)

    nodata_mask = np.isnan(patch[0]) | (patch[0] <= -1.0)
    if np.all(nodata_mask):
        return None

    # True-color RGB (B4, B3, B2) contrast-stretched & gamma-corrected
    rgb = np.stack([patch[2], patch[1], patch[0]], axis=-1)
    rgb = np.where(np.isnan(rgb) | (rgb < 0), 0.0, rgb)
    rgb = np.clip((rgb - 0.02) / 0.28, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / 1.35)
    rgb_u8 = (rgb * 255).astype(np.uint8)

    out_size = 512
    img = Image.fromarray(rgb_u8, mode="RGB").resize((out_size, out_size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    cx = int(((col - c0) / max(w_win, 1)) * out_size)
    cy = int(((row - r0) / max(h_win, 1)) * out_size)
    draw.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), outline=(16, 185, 129), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Local 5x5 pixel mean spectral indices around clicked point
    lr, lc = row - r0, col - c0
    sub_mask = ~nodata_mask[max(0, lr - 2) : lr + 3, max(0, lc - 2) : lc + 3]
    indices = compute_all_indices(
        {
            "B3": patch[1, max(0, lr - 2) : lr + 3, max(0, lc - 2) : lc + 3],
            "B4": patch[2, max(0, lr - 2) : lr + 3, max(0, lc - 2) : lc + 3],
            "B8": patch[3, max(0, lr - 2) : lr + 3, max(0, lc - 2) : lc + 3],
            "B11": patch[4, max(0, lr - 2) : lr + 3, max(0, lc - 2) : lc + 3],
        },
        nodata_mask=~sub_mask,
    )
    return {
        "rgb_data_url": f"data:image/png;base64,{b64}",
        "ndvi": round(float(np.nanmean(indices["NDVI"])), 3) if np.any(sub_mask) else None,
        "ndbi": round(float(np.nanmean(indices["NDBI"])), 3) if np.any(sub_mask) else None,
        "mndwi": round(float(np.nanmean(indices["MNDWI"])), 3) if np.any(sub_mask) else None,
        "patch_km": round(w_win * 0.02, 2),
    }


def inspect_location_at_latlon(
    lat: float,
    lon: float,
    year: int,
    class_raster_path: Optional[str | Path],
    conf_raster_path: Optional[str | Path],
    sat_source: Optional[str],
    confidence_threshold: float = 0.65,
) -> dict[str, Any]:
    """Return classification, confidence, and Sentinel-2 RGB crop at (lat, lon) for a year."""
    class_name: Optional[str] = None
    confidence: Optional[float] = None
    in_bounds = False

    if class_raster_path and Path(class_raster_path).exists():
        with rasterio.open(class_raster_path) as src:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x, y = transformer.transform(lon, lat)
            r, c = src.index(x, y)
            if 0 <= r < src.height and 0 <= c < src.width:
                val = int(src.read(1, window=Window(c, r, 1, 1))[0, 0])
                if val != 255:
                    in_bounds = True
                    class_name = ID2LABEL.get(val, f"Class {val}")

    if in_bounds and conf_raster_path and Path(conf_raster_path).exists():
        with rasterio.open(conf_raster_path) as csrc:
            transformer = Transformer.from_crs("EPSG:4326", csrc.crs, always_xy=True)
            x, y = transformer.transform(lon, lat)
            r, c = csrc.index(x, y)
            if 0 <= r < csrc.height and 0 <= c < csrc.width:
                confidence = round(float(csrc.read(1, window=Window(c, r, 1, 1))[0, 0]), 4)

    sat_info = None
    sat_error = None
    if sat_source:
        try:
            sat_info = _read_satellite_patch_rgb_and_indices(sat_source, lat, lon)
        except Exception as exc:
            sat_error = str(exc)
            sat_info = None

    return {
        "year": year,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "in_bounds": in_bounds or (sat_info is not None),
        "landcover_class": class_name,
        "confidence": confidence,
        "is_uncertain": (confidence is not None and confidence < confidence_threshold),
        "satellite": sat_info,
        "satellite_error": sat_error,
    }
