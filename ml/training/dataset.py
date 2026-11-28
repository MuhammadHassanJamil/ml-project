"""Spatial-split PyTorch Dataset and Hugging Face Dataset exporter for Sentinel-2 patches."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class SentinelPatchDataset(Dataset):
    """PyTorch Dataset for multi-band Sentinel-2 patches with geometric augmentations."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        augment: bool = False,
        expected_channels: int = 6,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.expected_channels = expected_channels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.samples[idx]
        arr = np.load(rec["patch_file"]).astype(np.float32)  # (C, H, W)
        if arr.shape[0] > self.expected_channels:
            arr = arr[: self.expected_channels]

        # Clip surface reflectance to reasonable range [0, 1]
        arr = np.clip(arr, 0.0, 1.0)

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
        if split_name in splits:
            splits[split_name].append(p)

    return splits
