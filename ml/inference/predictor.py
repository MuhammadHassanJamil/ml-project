"""Tiled raster inference for LandWatch AI.

Supports overlapping sliding-window probability accumulation and flip TTA,
producing smoother, better-calibrated land-cover and confidence GeoTIFFs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
import torch
from transformers import ViTForImageClassification

from ml.training.dataset import prepare_patch_tensor
from ml.training.train import get_device


def classify_raster_with_vit(
    raster_path: str | Path,
    model_dir: str | Path,
    output_class_tif: str | Path,
    output_conf_tif: str | Path,
    tile_size: int = 64,
    stride: Optional[int] = None,
    batch_size: int = 64,
    use_tta: bool = False,
    nodata_class: int = 255,
) -> dict[str, Any]:
    """Run ViT classification over a multi-band Sentinel-2 GeoTIFF."""
    device = get_device()
    model = ViTForImageClassification.from_pretrained(model_dir).to(device)
    model.eval()
    expected_channels = int(model.config.num_channels)
    num_labels = int(model.config.num_labels)
    step = stride if stride is not None else tile_size

    with rasterio.open(raster_path) as src:
        data = src.read()  # (C, H, W)
        nodata = src.nodata
        meta = src.meta.copy()
        _, height, width = data.shape

    if nodata is not None and not np.isnan(nodata):
        valid_global = (data[0] != nodata) & (~np.isnan(data[0]))
    else:
        valid_global = ~np.isnan(data[0])

    prob_accum = np.zeros((num_labels, height, width), dtype=np.float32)
    weight_accum = np.zeros((height, width), dtype=np.float32)

    coords: list[tuple[int, int]] = []
    patches: list[np.ndarray] = []

    row_starts = list(range(0, max(1, height - tile_size + 1), step))
    if row_starts[-1] + tile_size < height:
        row_starts.append(max(0, height - tile_size))
    col_starts = list(range(0, max(1, width - tile_size + 1), step))
    if col_starts[-1] + tile_size < width:
        col_starts.append(max(0, width - tile_size))

    for r in row_starts:
        r_end = min(r + tile_size, height)
        for c in col_starts:
            c_end = min(c + tile_size, width)
            if np.mean(valid_global[r:r_end, c:c_end]) < 0.1:
                continue

            sub = data[:, r:r_end, c:c_end]
            feat = prepare_patch_tensor(sub, expected_channels=expected_channels)
            if feat.shape[1] < tile_size or feat.shape[2] < tile_size:
                padded = np.zeros((expected_channels, tile_size, tile_size), dtype=np.float32)
                padded[:, : r_end - r, : c_end - c] = feat
                feat = padded

            patches.append(feat)
            coords.append((r, c))

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_np = np.stack(patches[i : i + batch_size], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device)
            probs = torch.softmax(model(pixel_values=batch_t).logits, dim=-1)

            if use_tta:
                probs_flip = torch.softmax(
                    model(pixel_values=torch.flip(batch_t, dims=[3])).logits, dim=-1
                )
                probs = 0.5 * (probs + probs_flip)

            probs_np = probs.cpu().numpy()
            for idx, (r, c) in enumerate(coords[i : i + batch_size]):
                r_end = min(r + tile_size, height)
                c_end = min(c + tile_size, width)
                prob_accum[:, r:r_end, c:c_end] += probs_np[idx][:, None, None]
                weight_accum[r:r_end, c:c_end] += 1.0

    class_map = np.full((height, width), nodata_class, dtype=np.uint8)
    conf_map = np.zeros((height, width), dtype=np.float32)

    covered = (weight_accum > 0) & valid_global
    if np.any(covered):
        avg_probs = np.zeros_like(prob_accum)
        avg_probs[:, covered] = prob_accum[:, covered] / weight_accum[covered]
        class_map[covered] = np.argmax(avg_probs[:, covered], axis=0).astype(np.uint8)
        conf_map[covered] = np.max(avg_probs[:, covered], axis=0).astype(np.float32)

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
        "mean_confidence": round(
            float(np.mean(conf_map[covered])) if np.any(covered) else 0.0, 4
        ),
    }
