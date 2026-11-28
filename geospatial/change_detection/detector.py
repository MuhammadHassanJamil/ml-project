"""Pixel-by-pixel urban expansion & land-cover change detection engine.

Features:
- Aligns T1 and T2 classification rasters onto an identical CRS & grid before comparison.
- Enforces a confidence threshold: pixels below threshold in either year are placed
  into an explicit `Uncertain` category and NEVER counted as confirmed urban expansion.
- Computes accurate area in km2 (projected UTM / pixel area or geodesic scaling).
- Outputs full 5x5 transition matrix, agricultural->built-up conversion, vegetation & water
  change, urban growth percentage, and geographical quadrant hotspots.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling

from geospatial.preprocessing.raster_utils import align_raster_to_reference
from ml.models.vit_landcover import ID2LABEL


def _compute_pixel_area_km2(src: rasterio.DatasetReader) -> float:
    """Compute single-pixel area in km2. Uses projected meters directly if CRS is projected."""
    if src.crs is not None and src.crs.is_projected:
        px_w = abs(src.transform.a)
        px_h = abs(src.transform.e)
        return (px_w * px_h) / 1_000_000.0
    # Geographic CRS fallback: approximate at raster center latitude
    center_lat = (src.bounds.bottom + src.bounds.top) / 2.0
    m_per_deg_lat = 111_132.92
    m_per_deg_lon = 111_412.84 * np.cos(np.radians(center_lat))
    px_w_m = abs(src.transform.a) * m_per_deg_lon
    px_h_m = abs(src.transform.e) * m_per_deg_lat
    return float((px_w_m * px_h_m) / 1_000_000.0)


def detect_landcover_changes(
    t1_class_raster: str | Path,
    t2_class_raster: str | Path,
    year_t1: int,
    year_t2: int,
    t1_conf_raster: Optional[str | Path] = None,
    t2_conf_raster: Optional[str | Path] = None,
    confidence_threshold: float = 0.65,
    output_change_raster: Optional[str | Path] = None,
    nodata_class: int = 255,
) -> dict[str, Any]:
    """Compare two classified land-cover rasters pixel by pixel and compute urban expansion."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with rasterio.open(t1_class_raster) as ref_src, rasterio.open(t2_class_raster) as t2_src:
            needs_align = (
                ref_src.crs != t2_src.crs
                or ref_src.transform != t2_src.transform
                or ref_src.width != t2_src.width
                or ref_src.height != t2_src.height
            )

        t2_aligned_path = Path(t2_class_raster)
        if needs_align:
            t2_aligned_path = tmp / "t2_aligned.tif"
            align_raster_to_reference(
                t2_class_raster, t1_class_raster, t2_aligned_path, resampling=Resampling.nearest
            )

        with rasterio.open(t1_class_raster) as s1, rasterio.open(t2_aligned_path) as s2:
            c1 = s1.read(1)
            c2 = s2.read(1)
            px_area_km2 = _compute_pixel_area_km2(s1)
            meta = s1.meta.copy()
            height, width = c1.shape
            transform = s1.transform
            crs = s1.crs

        valid_mask = (c1 != nodata_class) & (c2 != nodata_class)
        uncertain_mask = np.zeros_like(valid_mask, dtype=bool)

        if t1_conf_raster is not None and t2_conf_raster is not None:
            t2_conf_path = Path(t2_conf_raster)
            if needs_align:
                t2_conf_aligned = tmp / "t2_conf_aligned.tif"
                align_raster_to_reference(
                    t2_conf_raster, t1_class_raster, t2_conf_aligned, resampling=Resampling.bilinear
                )
                t2_conf_path = t2_conf_aligned
            with rasterio.open(t1_conf_raster) as cf1, rasterio.open(t2_conf_path) as cf2:
                conf1 = cf1.read(1)
                conf2 = cf2.read(1)
            uncertain_mask = valid_mask & ((conf1 < confidence_threshold) | (conf2 < confidence_threshold))

        certain_mask = valid_mask & (~uncertain_mask)

        # Class-wise areas in km2 (over certain pixels)
        t1_areas = {
            ID2LABEL[k]: round(float(np.sum(certain_mask & (c1 == k)) * px_area_km2), 4)
            for k in range(5)
        }
        t2_areas = {
            ID2LABEL[k]: round(float(np.sum(certain_mask & (c2 == k)) * px_area_km2), 4)
            for k in range(5)
        }

        # 5x5 transition matrix (rows = T1, cols = T2) in km2
        transition_matrix_km2: list[list[float]] = []
        for i in range(5):
            row_vals = []
            for j in range(5):
                area_km2 = float(np.sum(certain_mask & (c1 == i) & (c2 == j)) * px_area_km2)
                row_vals.append(round(area_km2, 4))
            transition_matrix_km2.append(row_vals)

        existing_built_up_km2 = transition_matrix_km2[0][0]
        agri_to_built_km2 = transition_matrix_km2[1][0]
        veg_to_built_km2 = transition_matrix_km2[2][0]
        bare_to_built_km2 = transition_matrix_km2[3][0]
        water_to_built_km2 = transition_matrix_km2[4][0]
        newly_built_up_km2 = round(
            agri_to_built_km2 + veg_to_built_km2 + bare_to_built_km2 + water_to_built_km2, 4
        )

        prev_built = t1_areas["Built-up"]
        new_built = t2_areas["Built-up"]
        urban_growth_pct = (
            round(((new_built - prev_built) / prev_built) * 100.0, 2) if prev_built > 0 else None
        )

        total_monitored_km2 = round(float(np.sum(valid_mask) * px_area_km2), 4)
        uncertain_km2 = round(float(np.sum(uncertain_mask) * px_area_km2), 4)
        built_up_pct_of_district = (
            round((new_built / total_monitored_km2) * 100.0, 2) if total_monitored_km2 > 0 else 0.0
        )

        # Zone-wise newly built-up breakdown (NW, NE, SW, SE quadrants)
        mid_r, mid_c = height // 2, width // 2
        new_built_mask = certain_mask & (c1 != 0) & (c2 == 0)
        zones = {
            "North-West": round(float(np.sum(new_built_mask[:mid_r, :mid_c]) * px_area_km2), 4),
            "North-East": round(float(np.sum(new_built_mask[:mid_r, mid_c:]) * px_area_km2), 4),
            "South-West": round(float(np.sum(new_built_mask[mid_r:, :mid_c]) * px_area_km2), 4),
            "South-East": round(float(np.sum(new_built_mask[mid_r:, mid_c:]) * px_area_km2), 4),
        }

        # Extract sample hotspot coordinates for newly built-up pixels
        hotspots: list[dict[str, Any]] = []
        ys, xs = np.where(new_built_mask)
        if len(ys) > 0:
            transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True) if crs else None
            step = max(1, len(ys) // 25)
            for r_idx, c_idx in zip(ys[::step][:25], xs[::step][:25]):
                x_coord, y_coord = transform @ (int(c_idx) + 0.5, int(r_idx) + 0.5)
                if transformer is not None:
                    lon, lat = transformer.transform(x_coord, y_coord)
                else:
                    lon, lat = x_coord, y_coord
                hotspots.append(
                    {
                        "lat": round(float(lat), 6),
                        "lon": round(float(lon), 6),
                        "previous_class": ID2LABEL.get(int(c1[r_idx, c_idx]), "Unknown"),
                        "current_class": "Built-up",
                    }
                )

        if output_change_raster is not None:
            # Encode change map: 0=Unchanged, 1=Existing Built-up, 2=Agri->Built,
            # 3=Veg->Built, 4=Bare->Built, 5=Water->Built, 6=Other Change, 7=Uncertain, 255=NoData
            change_map = np.full((height, width), 255, dtype=np.uint8)
            change_map[certain_mask & (c1 == c2)] = 0
            change_map[certain_mask & (c1 == 0) & (c2 == 0)] = 1
            change_map[certain_mask & (c1 == 1) & (c2 == 0)] = 2
            change_map[certain_mask & (c1 == 2) & (c2 == 0)] = 3
            change_map[certain_mask & (c1 == 3) & (c2 == 0)] = 4
            change_map[certain_mask & (c1 == 4) & (c2 == 0)] = 5
            change_map[certain_mask & (c1 != c2) & (c2 != 0)] = 6
            change_map[uncertain_mask] = 7

            out_path = Path(output_change_raster)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_meta = meta.copy()
            out_meta.update({"count": 1, "dtype": "uint8", "nodata": 255, "compress": "deflate"})
            with rasterio.open(out_path, "w", **out_meta) as dst:
                dst.write(change_map, 1)

    return {
        "year_t1": year_t1,
        "year_t2": year_t2,
        "confidence_threshold": confidence_threshold,
        "pixel_area_km2": round(px_area_km2, 8),
        "total_monitored_km2": total_monitored_km2,
        "uncertain_area_km2": uncertain_km2,
        "t1_class_areas_km2": t1_areas,
        "t2_class_areas_km2": t2_areas,
        "existing_built_up_km2": existing_built_up_km2,
        "newly_built_up_km2": newly_built_up_km2,
        "built_up_percentage_of_district": built_up_pct_of_district,
        "urban_growth_percentage": urban_growth_pct,
        "conversions_to_built_up_km2": {
            "Agricultural land -> Built-up": agri_to_built_km2,
            "Vegetation -> Built-up": veg_to_built_km2,
            "Bare land -> Built-up": bare_to_built_km2,
            "Water -> Built-up": water_to_built_km2,
        },
        "agricultural_net_change_km2": round(t2_areas["Agricultural land"] - t1_areas["Agricultural land"], 4),
        "vegetation_net_change_km2": round(t2_areas["Vegetation"] - t1_areas["Vegetation"], 4),
        "water_net_change_km2": round(t2_areas["Water"] - t1_areas["Water"], 4),
        "transition_matrix_km2": transition_matrix_km2,
        "class_labels": [ID2LABEL[i] for i in range(5)],
        "zone_expansion_km2": zones,
        "hotspots": hotspots,
    }
