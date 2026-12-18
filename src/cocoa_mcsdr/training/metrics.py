"""Classification metrics used for validation and final test evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import pandas as pd


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_pred_array = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_array,
        y_pred_array,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_array, y_pred_array, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )
    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(class_names):
        per_class[str(name)] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
            "predicted": int((y_pred_array == idx).sum()),
        }
    return {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)) if len(y_true_array) else 0.0,
        "macro_precision": float(np.mean(precision)) if len(precision) else 0.0,
        "macro_recall": float(np.mean(recall)) if len(recall) else 0.0,
        "macro_f1": float(np.mean(f1)) if len(f1) else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_matrix_normalized": cm_normalized.astype(float).tolist(),
        "num_samples": int(len(y_true_array)),
    }


def metrics_to_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for class_name, values in metrics["per_class"].items():
        rows.append({"class_name": class_name, **values})
    return pd.DataFrame(rows, columns=["class_name", "precision", "recall", "f1", "support", "predicted"])
