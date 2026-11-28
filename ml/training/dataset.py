"""Spatial-split PyTorch Dataset and feature engineering for Sentinel-2 patches."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from geospatial.indices.spectral_indices import compute_mndwi, compute_ndbi, compute_ndvi


def prepare_patch_tensor(arr: np.ndarray, expected_channels: int = 9) -> np.ndarray:
    """Normalize 6-band Sentinel-2 patch [0, 1] and optionally append NDVI, NDBI, MNDWI.

    When expected_channels == 9 and arr has >= 5 bands (B2, B3, B4, B8, B11, ...),
    appends rescaled indices ((idx + 1.0) * 0.5 in [0, 1]) so train and inference match.
    """
    base = np.clip(np.nan_to_num(arr, nan=0.0).astype(np.float32), 0.0, 1.0)
    if expected_channels <= base.shape[0]:
        return base[:expected_channels]

    if expected_channels == 9 and base.shape[0] >= 5:
        b3, b4, b8, b11 = base[1], base[2], base[3], base[4]
        ndvi = np.nan_to_num(compute_ndvi(b8, b4), nan=0.0)
        ndbi = np.nan_to_num(compute_ndbi(b11, b8), nan=0.0)
        mndwi = np.nan_to_num(compute_mndwi(b3, b11), nan=0.0)
        extra = np.stack([(ndvi + 1.0) * 0.5, (ndbi + 1.0) * 0.5, (mndwi + 1.0) * 0.5], axis=0)
        base6 = base[:6] if base.shape[0] >= 6 else np.pad(base, ((0, 6 - base.shape[0]), (0, 0), (0, 0)))
        return np.concatenate([base6, np.clip(extra, 0.0, 1.0)], axis=0).astype(np.float32)

    pad_c = expected_channels - base.shape[0]
    return np.pad(base, ((0, pad_c), (0, 0), (0, 0))).astype(np.float32)


class SentinelPatchDataset(Dataset):
    """PyTorch Dataset for multi-band Sentinel-2 patches with geometric augmentations."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        augment: bool = False,
        expected_channels: int = 9,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.expected_channels = expected_channels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.samples[idx]
        raw = np.load(rec["patch_file"]).astype(np.float32)
        arr = prepare_patch_tensor(raw, expected_channels=self.expected_channels)

        if self.augment:
            if random.random() < 0.5:
                arr = np.flip(arr, axis=1).copy()
            if random.random() < 0.5:
                arr = np.flip(arr, axis=2).copy()
            k = random.randint(0, 3)
            if k > 0:
                arr = np.rot90(arr, k=k, axes=(1, 2)).copy()

        label = rec.get("reviewed_label_id")
        if label is None:
            label = rec.get("weak_label_id")

        return torch.from_numpy(arr), torch.tensor(int(label), dtype=torch.long)


def load_spatial_splits_from_manifest(
    manifest_path: str | Path,
    require_human_review: bool = False,
    min_train_purity: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Load train/val/test splits from a review manifest, preserving spatial block separation."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for p in manifest.get("patches", []):
        if p.get("review_status") == "excluded":
            continue
        label = p.get("reviewed_label_id")
        if label is None:
            if require_human_review:
                continue
            label = p.get("weak_label_id")
        if label is None:
            continue
        split_name = p.get("split", "train")
        if split_name not in splits:
            continue
        if split_name == "train" and min_train_purity > 0.0:
            if float(p.get("label_purity", 1.0)) < min_train_purity:
                continue
        splits[split_name].append(p)

    return splits
