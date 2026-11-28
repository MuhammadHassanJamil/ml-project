"""Dataset preparation & human-in-the-loop labeling workflow for LandWatch AI.

1. Divides Sentinel-2 GeoTIFF composites into fixed-size patches (e.g., 64x64).
2. Associates every patch with its exact WGS84 centroid, bounding box, and source raster.
3. Computes spectral indices (NDVI, NDBI, MNDWI) to generate *weak candidate labels*
   (or ingests Dynamic World / ESA WorldCover reference rasters when provided).
4. Exports a review manifest (JSON) for human inspection & correction.
5. Excludes ambiguous or high-nodata samples and assigns spatial-block split IDs
   (train / val / test) to prevent spatial data leakage between neighboring tiles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from pyproj import Transformer

from geospatial.indices.spectral_indices import compute_all_indices

LANDCOVER_CLASSES = {
    0: "Built-up",
    1: "Agricultural land",
    2: "Vegetation",
    3: "Bare land",
    4: "Water",
}


@dataclass
class PatchRecord:
    patch_id: str
    source_raster: str
    year: int
    row_idx: int
    col_idx: int
    centroid_lat: float
    centroid_lon: float
    bbox_wgs84: list[float]
    spatial_block_id: str
    split: str  # train | val | test
    valid_fraction: float
    mean_ndvi: float
    mean_ndbi: float
    mean_mndwi: float
    weak_label_id: Optional[int]
    weak_label_name: Optional[str]
    label_source: str
    reviewed_label_id: Optional[int] = None
    review_status: str = "pending"  # pending | approved | corrected | excluded
    reviewer_notes: str = ""
    patch_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _suggest_weak_label(mean_ndvi: float, mean_ndbi: float, mean_mndwi: float) -> tuple[Optional[int], str]:
    """Generate a heuristic spectral weak label (NOT ground truth; requires human review)."""
    if mean_mndwi > 0.15 and mean_ndvi < 0.15:
        return 4, "Water"
    if mean_ndvi > 0.45:
        return 2, "Vegetation"
    if 0.25 <= mean_ndvi <= 0.45 and mean_ndbi < 0.05:
        return 1, "Agricultural land"
    if mean_ndbi > 0.05 and mean_ndvi < 0.25:
        return 0, "Built-up"
    if mean_ndvi < 0.20 and mean_ndbi <= 0.05:
        return 3, "Bare land"
    return None, "Ambiguous"


def _assign_spatial_split(
    row_idx: int,
    col_idx: int,
    block_size_tiles: int = 4,
) -> tuple[str, str]:
    """Assign deterministic spatial-block split (train/val/test) to prevent spatial leakage."""
    bx = col_idx // block_size_tiles
    by = row_idx // block_size_tiles
    block_id = f"B_{by}_{bx}"
    # Deterministic spatial hash across blocks (~70% train, ~15% val, ~15% test)
    bucket = (by * 7 + bx * 13) % 20
    if bucket < 14:
        split = "train"
    elif bucket < 17:
        split = "val"
    else:
        split = "test"
    return block_id, split


def extract_patches_for_labeling(
    raster_path: str | Path,
    year: int,
    output_dir: str | Path = "data/training",
    patch_size: int = 64,
    stride: int = 64,
    min_valid_fraction: float = 0.85,
    reference_label_raster: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Extract GeoTIFF image patches (.npy) + review manifest from a Sentinel-2 composite."""
    out_dir = Path(output_dir)
    patches_dir = out_dir / "patches" / str(year)
    patches_dir.mkdir(parents=True, exist_ok=True)

    records: list[PatchRecord] = []

    with rasterio.open(raster_path) as src:
        transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        nodata = src.nodata
        data = src.read()  # (C, H, W)
        ref_labels = None
        if reference_label_raster is not None:
            with rasterio.open(reference_label_raster) as ref_src:
                ref_labels = ref_src.read(1)

        _, height, width = data.shape
        for r in range(0, height - patch_size + 1, stride):
            for c in range(0, width - patch_size + 1, stride):
                patch = data[:, r : r + patch_size, c : c + patch_size]
                if nodata is not None and not np.isnan(nodata):
                    valid_mask = (patch[0] != nodata) & (~np.isnan(patch[0]))
                else:
                    valid_mask = ~np.isnan(patch[0])

                valid_frac = float(np.mean(valid_mask))
                if valid_frac < min_valid_fraction:
                    continue

                # Compute bounding box & centroid in WGS84
                x_left, y_top = src.xy(r, c, offset="ul")
                x_right, y_bottom = src.xy(r + patch_size - 1, c + patch_size - 1, offset="lr")
                lon_min, lat_max = transformer.transform(x_left, y_top)
                lon_max, lat_min = transformer.transform(x_right, y_bottom)
                c_lon = (lon_min + lon_max) / 2.0
                c_lat = (lat_min + lat_max) / 2.0

                # Spectral indices (assuming standard band order B2, B3, B4, B8, B11, B12)
                if patch.shape[0] >= 5:
                    bands = {
                        "B3": patch[1],
                        "B4": patch[2],
                        "B8": patch[3],
                        "B11": patch[4],
                    }
                    indices = compute_all_indices(bands, nodata_mask=~valid_mask)
                    m_ndvi = float(np.nanmean(indices["NDVI"]))
                    m_ndbi = float(np.nanmean(indices["NDBI"]))
                    m_mndwi = float(np.nanmean(indices["MNDWI"]))
                else:
                    m_ndvi = m_ndbi = m_mndwi = 0.0

                if ref_labels is not None:
                    sub_lbl = ref_labels[r : r + patch_size, c : c + patch_size]
                    vals, counts = np.unique(sub_lbl[valid_mask], return_counts=True)
                    if len(vals) > 0:
                        weak_id = int(vals[np.argmax(counts)])
                        weak_name = LANDCOVER_CLASSES.get(weak_id, "Unknown")
                        label_source = "reference_raster_weak_label"
                    else:
                        weak_id, weak_name = None, "Ambiguous"
                        label_source = "reference_raster_empty"
                else:
                    weak_id, weak_name = _suggest_weak_label(m_ndvi, m_ndbi, m_mndwi)
                    label_source = "spectral_heuristic_weak_label"

                row_idx = r // stride
                col_idx = c // stride
                block_id, split = _assign_spatial_split(row_idx, col_idx)
                patch_id = f"{year}_r{r:04d}_c{c:04d}"
                patch_file = patches_dir / f"{patch_id}.npy"
                np.save(patch_file, np.nan_to_num(patch, nan=0.0).astype(np.float32))

                records.append(
                    PatchRecord(
                        patch_id=patch_id,
                        source_raster=str(raster_path),
                        year=year,
                        row_idx=row_idx,
                        col_idx=col_idx,
                        centroid_lat=round(c_lat, 6),
                        centroid_lon=round(c_lon, 6),
                        bbox_wgs84=[round(lon_min, 6), round(lat_min, 6), round(lon_max, 6), round(lat_max, 6)],
                        spatial_block_id=block_id,
                        split=split,
                        valid_fraction=round(valid_frac, 4),
                        mean_ndvi=round(m_ndvi, 4),
                        mean_ndbi=round(m_ndbi, 4),
                        mean_mndwi=round(m_mndwi, 4),
                        weak_label_id=weak_id,
                        weak_label_name=weak_name,
                        label_source=label_source,
                        patch_file=str(patch_file),
                    )
                )

    manifest_path = out_dir / f"review_manifest_{year}.json"
    manifest = {
        "year": year,
        "source_raster": str(raster_path),
        "patch_size": patch_size,
        "stride": stride,
        "total_patches": len(records),
        "classes": LANDCOVER_CLASSES,
        "limitations": (
            "Weak labels are generated from spectral heuristics or reference products and MUST "
            "be reviewed by a human analyst before being treated as ground truth."
        ),
        "patches": [rec.to_dict() for rec in records],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "total_patches": len(records),
        "splits": {
            s: sum(1 for r in records if r.split == s) for s in ("train", "val", "test")
        },
    }


def apply_human_review(
    manifest_path: str | Path,
    patch_id: str,
    review_status: str,
    reviewed_label_id: Optional[int] = None,
    reviewer_notes: str = "",
) -> dict[str, Any]:
    """Update a patch's human review status ('approved', 'corrected', 'excluded')."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for p in manifest["patches"]:
        if p["patch_id"] == patch_id:
            p["review_status"] = review_status
            if reviewed_label_id is not None:
                p["reviewed_label_id"] = reviewed_label_id
            elif review_status == "approved" and p["reviewed_label_id"] is None:
                p["reviewed_label_id"] = p["weak_label_id"]
            p["reviewer_notes"] = reviewer_notes
            path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return p
    raise KeyError(f"Patch '{patch_id}' not found in {manifest_path}")
