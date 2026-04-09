"""
evaluate_model.py
-----------------
Evaluate a trained model on the test set and visualize metrics:
- Accuracy, precision, recall, F1-score, ROC-AUC
- Confusion matrix
- ROC curve
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import tensorflow as tf

from training.config import TEST_DIR, CLASS_NAMES
from preprocessing.preprocessing_utils import get_image_size
from evaluation.evaluation_metrics import (
    compute_classification_metrics,
    compute_confusion,
    compute_roc_curve,
)
from evaluation.plot_utils import (
    plot_confusion_matrix,
    plot_roc_curve,
)


def load_test_dataset(batch_size: int = 32) -> tf.data.Dataset:
    img_height, img_width = get_image_size()
    ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=list(CLASS_NAMES),
        color_mode="rgb",
        batch_size=batch_size,
        image_size=(img_height, img_width),
        shuffle=False,
    )
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255.0)
    ds = ds.map(lambda x, y: (normalization_layer(x), y))
    return ds


def evaluate_model(model_path: str, batch_size: int = 32):
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    test_ds = load_test_dataset(batch_size=batch_size)

    # Collect predictions and labels
    y_true_list = []
    y_pred_list = []
    for batch_x, batch_y in test_ds:
        y_true_list.append(np.argmax(batch_y.numpy(), axis=1))
        y_pred_list.append(model.predict(batch_x, verbose=0))

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred_probs = np.concatenate(y_pred_list, axis=0)

    metrics = compute_classification_metrics(y_true, y_pred_probs)
    cm = compute_confusion(y_true, y_pred_probs)
    fpr, tpr, _ = compute_roc_curve(y_true, y_pred_probs)

    print("Evaluation metrics on test set:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    plot_confusion_matrix(cm, class_names=list(CLASS_NAMES))
    plot_roc_curve(fpr, tpr, metrics["roc_auc"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained NeuroVision model.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained model (.h5).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args.model_path, batch_size=args.batch_size)

