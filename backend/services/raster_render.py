"""Render GeoTIFF classification/change/satellite rasters to PNG overlays with WGS84 bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer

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
    Image.fromarray(rgba, mode="RGBA").save(out)

    return {
        "png_path": str(out),
        "bounds_leaflet": [[float(lat_min), float(lon_min)], [float(lat_max), float(lon_max)]],
        "width": w,
        "height": h,
    }
