"""Tiled raster inference for LandWatch AI.

Produces:
- Land-cover classification GeoTIFF (uint8 class IDs 0..4, nodata=255)
- Classification confidence GeoTIFF (float32 max softmax probability 0.0..1.0)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from transformers import ViTForImageClassification

from ml.training.train import get_device


def classify_raster_with_vit(
    raster_path: str | Path,
    model_dir: str | Path,
    output_class_tif: str | Path,
    output_conf_tif: str | Path,
    tile_size: int = 64,
    batch_size: int = 16,
    nodata_class: int = 255,
) -> dict[str, Any]:
    """Run ViT classification over a multi-band Sentinel-2 GeoTIFF in non-overlapping tiles."""
    device = get_device()
    model = ViTForImageClassification.from_pretrained(model_dir).to(device)
    model.eval()
    expected_channels = int(model.config.num_channels)

    with rasterio.open(raster_path) as src:
        data = src.read()  # (C, H, W)
        nodata = src.nodata
        meta = src.meta.copy()
        _, height, width = data.shape

    class_map = np.full((height, width), nodata_class, dtype=np.uint8)
    conf_map = np.zeros((height, width), dtype=np.float32)

    coords: list[tuple[int, int]] = []
    patches: list[np.ndarray] = []

    for r in range(0, height, tile_size):
        for c in range(0, width, tile_size):
            r_end = min(r + tile_size, height)
            c_end = min(c + tile_size, width)
            sub = data[:expected_channels, r:r_end, c:c_end]
            if nodata is not None and not np.isnan(nodata):
                valid = (sub[0] != nodata) & (~np.isnan(sub[0]))
            else:
                valid = ~np.isnan(sub[0])
            if np.mean(valid) < 0.1:
                continue

            padded = np.zeros((expected_channels, tile_size, tile_size), dtype=np.float32)
            padded[:, : r_end - r, : c_end - c] = np.clip(np.nan_to_num(sub, nan=0.0), 0.0, 1.0)
            patches.append(padded)
            coords.append((r, c))

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_np = np.stack(patches[i : i + batch_size], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device)
            logits = model(pixel_values=batch_t).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

            for idx, (r, c) in enumerate(coords[i : i + batch_size]):
                r_end = min(r + tile_size, height)
                c_end = min(c + tile_size, width)
                class_map[r:r_end, c:c_end] = int(pred_ids[idx].item())
                conf_map[r:r_end, c:c_end] = float(max_probs[idx].item())

    out_cls = Path(output_class_tif)
    out_cls.parent.mkdir(parents=True, exist_ok=True)
    cls_meta = meta.copy()
    cls_meta.update({"count": 1, "dtype": "uint8", "nodata": nodata_class, "compress": "deflate"})
    with rasterio.open(out_cls, "w", **cls_meta) as dst:
        dst.write(class_map, 1)

    out_cnf = Path(output_conf_tif)
    out_cnf.parent.mkdir(parents=True, exist_ok=True)
    cnf_meta = meta.copy()
    cnf_meta.update({"count": 1, "dtype": "float32", "nodata": 0.0, "compress": "deflate"})
    with rasterio.open(out_cnf, "w", **cnf_meta) as dst:
        dst.write(conf_map, 1)

    return {
        "class_raster": str(out_cls),
        "confidence_raster": str(out_cnf),
        "tiles_classified": len(coords),
        "mean_confidence": round(float(np.mean(conf_map[class_map != nodata_class])) if np.any(class_map != nodata_class) else 0.0, 4),
    }
