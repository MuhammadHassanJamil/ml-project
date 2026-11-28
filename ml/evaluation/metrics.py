"""Classification evaluation metrics (never fabricated; computed from predictions vs labels)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ml.models.vit_landcover import ID2LABEL


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute overall, macro, and per-class classification metrics."""
    labels_map = class_names or ID2LABEL
    label_ids = sorted(labels_map.keys())
    target_names = [labels_map[i] for i in label_ids]

    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_t, y_p))
    macro_p = float(precision_score(y_t, y_p, labels=label_ids, average="macro", zero_division=0))
    macro_r = float(recall_score(y_t, y_p, labels=label_ids, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_t, y_p, labels=label_ids, average="macro", zero_division=0))

    cm = confusion_matrix(y_t, y_p, labels=label_ids).tolist()
    report_dict = classification_report(
        y_t,
        y_p,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    per_class = []
    for i, name in zip(label_ids, target_names):
        entry = report_dict.get(name, {})
        per_class.append(
            {
                "class_id": i,
                "class_name": name,
                "precision": round(float(entry.get("precision", 0.0)), 4),
                "recall": round(float(entry.get("recall", 0.0)), 4),
                "f1": round(float(entry.get("f1-score", 0.0)), 4),
                "support": int(entry.get("support", 0)),
            }
        )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "class_labels": target_names,
        "per_class": per_class,
        "total_samples": int(len(y_t)),
    }
