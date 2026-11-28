"""Render GeoTIFF classification/change/satellite rasters to PNG overlays with WGS84 bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer

CLASS_COLORS_RGBA = {
    0: (239, 68, 68, 200),     # Built-up: Red
    1: (234, 179, 8, 190),     # Agricultural land: Amber/Gold
    2: (34, 197, 94, 190),     # Vegetation: Green
    3: (168, 162, 158, 170),   # Bare land: Warm Gray
    4: (59, 130, 246, 210),    # Water: Blue
}

CHANGE_COLORS_RGBA = {
    0: (0, 0, 0, 0),           # Unchanged: transparent
    1: (100, 116, 139, 140),   # Existing Built-up: Slate
    2: (249, 115, 22, 225),    # Agri -> Built-up: Orange
    3: (239, 68, 68, 225),     # Veg -> Built-up: Red
    4: (236, 72, 153, 225),    # Bare -> Built-up: Pink
    5: (168, 85, 247, 225),    # Water -> Built-up: Purple
    6: (234, 179, 8, 150),     # Other change: Yellow
    7: (148, 163, 184, 120),   # Uncertain: Muted Gray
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
