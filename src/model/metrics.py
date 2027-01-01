"""Metrics for the illicit class."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the threshold with the highest F1. Use validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Precision, recall and F1 at ``threshold``, plus PR-AUC and ROC-AUC."""
    predicted = (scores >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) > 1
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)) if both_classes else 0.0,
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else 0.0,
    }
