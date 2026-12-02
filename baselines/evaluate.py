"""Evaluation metrics matching IHC (EMNLP 2021) and SBIC (ACL 2020) papers."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Sequence[str],
    pos_label_idx: Optional[int] = 1,
) -> Dict[str, object]:
    """Compute Macro P/R/F1, Accuracy, Weighted F1, Binary P/R/F1, and per-class scores."""
    n_classes = len(label_names)
    labels_idx = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0
    )
    per_class: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(label_names):
        per_class[str(name)] = {
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1": float(per_f1[idx]),
            "support": int(per_sup[idx]),
        }

    result: Dict[str, object] = {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels_idx
        ).tolist(),
    }

    if n_classes == 2 and pos_label_idx is not None:
        bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            pos_label=pos_label_idx,
            average="binary",
            zero_division=0,
        )
        result["binary_precision"] = float(bin_p)
        result["binary_recall"] = float(bin_r)
        result["binary_f1"] = float(bin_f1)
    else:
        result["binary_precision"] = None
        result["binary_recall"] = None
        result["binary_f1"] = None

    return result
