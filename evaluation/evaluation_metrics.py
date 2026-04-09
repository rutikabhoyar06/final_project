"""
evaluation_metrics.py
---------------------
Utility functions for computing metrics (accuracy, precision, recall, F1, ROC-AUC)
and confusion matrices for the NeuroVision project.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred_probs: np.ndarray
) -> Dict[str, float]:
    """
    Compute metrics given ground truth labels and predicted probabilities.

    Parameters
    ----------
    y_true : np.ndarray of shape (N,)
        Ground truth class indices.
    y_pred_probs : np.ndarray of shape (N, 2)
        Predicted probabilities for each class.
        Column 0 = glaucoma, Column 1 = normal (by convention).
    """
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary", pos_label=0)
    rec = recall_score(y_true, y_pred, average="binary", pos_label=0)
    f1 = f1_score(y_true, y_pred, average="binary", pos_label=0)

    # For ROC-AUC, use probability of positive class (here, glaucoma=0)
    y_score = y_pred_probs[:, 0]
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except ValueError:
        roc_auc = float("nan")

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
    }


def compute_confusion(y_true: np.ndarray, y_pred_probs: np.ndarray) -> np.ndarray:
    """
    Compute confusion matrix using predicted probabilities.
    """
    y_pred = np.argmax(y_pred_probs, axis=1)
    return confusion_matrix(y_true, y_pred)


def compute_roc_curve(
    y_true: np.ndarray, y_pred_probs: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC curve points for plotting.
    """
    y_score = y_pred_probs[:, 0]
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=0)
    return fpr, tpr, thresholds

