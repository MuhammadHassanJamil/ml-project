"""Spectral indices for Sentinel-2 Surface Reflectance imagery.

Computes:
- NDVI = (B8 - B4) / (B8 + B4)
- NDBI = (B11 - B8) / (B11 + B8)
- MNDWI = (B3 - B11) / (B3 + B11)

Note: Spectral indices are supporting features, not definitive land-cover labels.
B11 (SWIR1) has a native 20m resolution; resampling to 10m does not add spatial detail.
"""

from __future__ import annotations

import numpy as np


def normalized_difference(
    band_a: np.ndarray,
    band_b: np.ndarray,
    nodata_mask: np.ndarray | None = None,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Compute (band_a - band_b) / (band_a + band_b) safely."""
    a = band_a.astype(np.float32)
    b = band_b.astype(np.float32)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.where(np.abs(denom) > 1e-6, (a - b) / denom, fill_value)
    idx = np.clip(idx, -1.0, 1.0).astype(np.float32)
    if nodata_mask is not None:
        idx = np.where(nodata_mask, fill_value, idx)
    return idx


def compute_ndvi(
    nir_b8: np.ndarray,
    red_b4: np.ndarray,
    nodata_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Normalized Difference Vegetation Index: (B8 - B4) / (B8 + B4)."""
    return normalized_difference(nir_b8, red_b4, nodata_mask=nodata_mask)


def compute_ndbi(
    swir1_b11: np.ndarray,
    nir_b8: np.ndarray,
    nodata_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Normalized Difference Built-up Index: (B11 - B8) / (B11 + B8)."""
    return normalized_difference(swir1_b11, nir_b8, nodata_mask=nodata_mask)


def compute_mndwi(
    green_b3: np.ndarray,
    swir1_b11: np.ndarray,
    nodata_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Modified Normalized Difference Water Index: (B3 - B11) / (B3 + B11)."""
    return normalized_difference(green_b3, swir1_b11, nodata_mask=nodata_mask)


def compute_all_indices(
    bands: dict[str, np.ndarray],
    nodata_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute NDVI, NDBI, and MNDWI from a dictionary of Sentinel-2 bands."""
    required = {"B3", "B4", "B8", "B11"}
    missing = required - set(bands.keys())
    if missing:
        raise ValueError(f"Missing required bands for spectral indices: {sorted(missing)}")
    return {
        "NDVI": compute_ndvi(bands["B8"], bands["B4"], nodata_mask=nodata_mask),
        "NDBI": compute_ndbi(bands["B11"], bands["B8"], nodata_mask=nodata_mask),
        "MNDWI": compute_mndwi(bands["B3"], bands["B11"], nodata_mask=nodata_mask),
    }
