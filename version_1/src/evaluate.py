from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils import ensure_dir


def _safe_auc(func: Any, y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    try:
        if len(np.unique(y_true)) < 2:
            return None
        return float(func(y_true, y_prob))
    except Exception:
        return None


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(roc_auc_score, y_true, y_prob),
        "pr_auc": _safe_auc(average_precision_score, y_true, y_prob),
        "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def save_predictions(ids, y_true, y_prob, output_path, threshold: float = 0.5, id_col: str = "学号", label_col: str = "是否辍学") -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    y_prob = np.asarray(y_prob, dtype=float)
    df = pd.DataFrame(
        {
            id_col: ids,
            label_col: y_true,
            "pred_prob": y_prob,
            "pred_label": (y_prob >= threshold).astype(int),
        }
    )
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
