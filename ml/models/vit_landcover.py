"""Vision Transformer (ViT) for Sentinel-2 Land-Cover Classification — Trained FROM SCRATCH.

Per academic & engineering requirements, this module NEVER loads pretrained weights.
Parameters are randomly initialized via Hugging Face `ViTConfig` and `ViTForImageClassification`.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from transformers import ViTConfig, ViTForImageClassification

ID2LABEL = {
    0: "Built-up",
    1: "Agricultural land",
    2: "Vegetation",
    3: "Bare land",
    4: "Water",
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


@dataclass
class LandCoverViTSettings:
    """Configurable ViT architecture hyperparameters."""

    image_size: int = 64
    patch_size: int = 8
    num_channels: int = 6
    hidden_size: int = 192
    num_hidden_layers: int = 4
    num_attention_heads: int = 3
    intermediate_size: int = 768
    num_labels: int = 5
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_vit_from_scratch(settings: LandCoverViTSettings | None = None) -> ViTForImageClassification:
    """Instantiate a randomly initialized ViTForImageClassification from ViTConfig."""
    cfg_settings = settings or LandCoverViTSettings()
    config = ViTConfig(
        image_size=cfg_settings.image_size,
        patch_size=cfg_settings.patch_size,
        num_channels=cfg_settings.num_channels,
        hidden_size=cfg_settings.hidden_size,
        num_hidden_layers=cfg_settings.num_hidden_layers,
        num_attention_heads=cfg_settings.num_attention_heads,
        intermediate_size=cfg_settings.intermediate_size,
        num_labels=cfg_settings.num_labels,
        hidden_dropout_prob=cfg_settings.hidden_dropout_prob,
        attention_probs_dropout_prob=cfg_settings.attention_probs_dropout_prob,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    # Random initialization — no from_pretrained() call
    model = ViTForImageClassification(config)
    return model


def count_parameters(model: ViTForImageClassification) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}
