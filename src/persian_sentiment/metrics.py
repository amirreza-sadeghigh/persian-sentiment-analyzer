"""Evaluation metrics shared by the training and reporting scripts."""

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

from persian_sentiment.labels import SENTIMENT_LABELS


def compute_metrics(y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]) -> dict[str, Any]:
    """Compute accuracy, macro F1, and a confusion matrix for binary sentiment."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    matrix = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=list(SENTIMENT_LABELS),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "n_samples": int(len(y_true_arr)),
    }
