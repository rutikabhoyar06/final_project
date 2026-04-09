"""
plot_utils.py
-------------
Helper functions to visualize:
- Training curves (accuracy & loss)
- ROC curves
- Confusion matrices
"""

from __future__ import annotations

from typing import Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_training_curves(history: Dict[str, Sequence[float]], title: str = ""):
    """
    Plot training and validation accuracy/loss curves from a Keras History.history dict.
    """
    acc = history.get("accuracy") or history.get("categorical_accuracy")
    val_acc = history.get("val_accuracy") or history.get("val_categorical_accuracy")
    loss = history.get("loss")
    val_loss = history.get("val_loss")

    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, "b-o", label="Train Acc")
    if val_acc is not None:
        plt.plot(epochs, val_acc, "r-o", label="Val Acc")
    plt.title("Accuracy" + (f" - {title}" if title else ""))
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, "b-o", label="Train Loss")
    if val_loss is not None:
        plt.plot(epochs, val_loss, "r-o", label="Val Loss")
    plt.title("Loss" + (f" - {title}" if title else ""))
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


def plot_roc_curve(
    fpr: np.ndarray, tpr: np.ndarray, roc_auc: float, title: str = "ROC Curve"
):
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def save_training_curves_to_file(
    history: Dict[str, Sequence[float]],
    out_path: str,
    title: str = "",
) -> None:
    """
    Save training vs validation accuracy and loss to a PNG file (no plt.show).
    """
    acc = history.get("accuracy") or history.get("categorical_accuracy")
    val_acc = history.get("val_accuracy") or history.get("val_categorical_accuracy")
    loss = history.get("loss")
    val_loss = history.get("val_loss")

    if not loss:
        return

    epochs = range(1, len(loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, acc, "b-o", label="Train Acc", markersize=4)
    if val_acc is not None:
        axes[0].plot(epochs, val_acc, "r-s", label="Val Acc", markersize=4)
    axes[0].set_title("Accuracy" + (f" — {title}" if title else ""))
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, loss, "b-o", label="Train Loss", markersize=4)
    if val_loss is not None:
        axes[1].plot(epochs, val_loss, "r-s", label="Val Loss", markersize=4)
    axes[1].set_title("Loss" + (f" — {title}" if title else ""))
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_confusion_matrix_to_file(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: str,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_roc_curve_to_file(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    out_path: str,
    title: str = "ROC Curve",
) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_multi_model_roc_curves(
    curves: list[tuple[str, np.ndarray, np.ndarray, float]],
    out_path: str,
    title: str = "ROC Curves — All Models",
) -> None:
    """Plot multiple ROC curves on one figure (model_name, fpr, tpr, auc)."""
    plt.figure(figsize=(8, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(curves), 1)))
    for i, (name, fpr, tpr, auc) in enumerate(curves):
        plt.plot(
            fpr,
            tpr,
            lw=2,
            color=colors[i % len(colors)],
            label=f"{name} (AUC={auc:.4f})",
        )
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

