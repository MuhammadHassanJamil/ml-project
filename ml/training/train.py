"""Custom PyTorch training loop for LandCover ViT trained FROM SCRATCH.

Features:
- Reproducible random seeds
- AdamW optimizer + CosineAnnealingLR scheduler
- Early stopping on validation macro F1 / loss
- Best-model checkpointing + training history JSON
- Automatic device selection (CUDA -> MPS -> CPU) and mixed precision on CUDA
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.evaluation.metrics import compute_classification_metrics
from ml.models.vit_landcover import (
    LandCoverViTSettings,
    build_vit_from_scratch,
    count_parameters,
)


@dataclass
class TrainingConfig:
    epochs: int = 25
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    label_smoothing: float = 0.05
    max_class_weight: float = 3.5
    patience: int = 6
    seed: int = 42
    use_amp: bool = True
    use_class_weights: bool = True
    output_dir: str = "ml/checkpoints/vit_lahore_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_dataloader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(pixel_values=x)
            loss = criterion(outputs.logits, y)
            total_loss += float(loss.item()) * x.size(0)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    avg_loss = total_loss / max(len(all_targets), 1)
    metrics = compute_classification_metrics(all_targets, all_preds)
    return avg_loss, metrics


def train_vit_from_scratch(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset | None = None,
    vit_settings: LandCoverViTSettings | None = None,
    train_cfg: TrainingConfig | None = None,
) -> dict[str, Any]:
    """Train a randomly initialized ViTForImageClassification and save checkpoints + evaluation."""
    cfg = train_cfg or TrainingConfig()
    v_cfg = vit_settings or LandCoverViTSettings()
    set_seed(cfg.seed)
    device = get_device()

    model = build_vit_from_scratch(v_cfg).to(device)
    param_info = count_parameters(model)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    class_weights = None
    if cfg.use_class_weights and len(train_dataset) > 0:
        if hasattr(train_dataset, "samples"):
            labels_list = [
                int(s["reviewed_label_id"] if s.get("reviewed_label_id") is not None else s["weak_label_id"])
                for s in train_dataset.samples
            ]
        else:
            labels_list = [int(train_dataset[i][1].item()) for i in range(len(train_dataset))]
        counts = np.bincount(labels_list, minlength=v_cfg.num_labels).astype(np.float32)
        valid_counts = counts > 0
        weights = np.ones(v_cfg.num_labels, dtype=np.float32)
        if np.any(valid_counts):
            weights[valid_counts] = np.sqrt(counts[valid_counts].max() / counts[valid_counts])
            weights = np.clip(weights, 1.0, cfg.max_class_weight)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    def _lr_lambda(epoch_idx: int) -> float:
        if cfg.warmup_epochs > 0 and epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(cfg.warmup_epochs)
        progress = float(epoch_idx - cfg.warmup_epochs) / float(max(cfg.epochs - cfg.warmup_epochs, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_cuda_amp = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                outputs = model(pixel_values=x)
                loss = criterion(outputs.logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            total_train += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(total_train, 1)
        val_loss, val_metrics = evaluate_dataloader(model, val_loader, criterion, device)

        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
        }
        history.append(epoch_rec)

        improved = val_metrics["macro_f1"] > best_val_f1 or (
            val_metrics["macro_f1"] == best_val_f1 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            model.save_pretrained(out_dir / "best_model")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    test_metrics = None
    if test_dataset is not None and len(test_dataset) > 0:
        from transformers import ViTForImageClassification

        best_model = ViTForImageClassification.from_pretrained(out_dir / "best_model").to(device)
        test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)
        _, test_metrics = evaluate_dataloader(best_model, test_loader, criterion, device)

    summary = {
        "model_architecture": "ViTForImageClassification (trained from scratch)",
        "pretrained_weights_used": False,
        "device": str(device),
        "parameters": param_info,
        "vit_settings": v_cfg.to_dict(),
        "training_config": cfg.to_dict(),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": round(best_val_loss, 5),
        "history": history,
        "test_metrics": test_metrics,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
