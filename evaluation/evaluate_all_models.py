"""
Evaluate all NeuroVision classification models on the test set.

Generates:
  1. ROC curve per model (+ combined ROC comparison)
  2. Training vs validation accuracy curve (from saved history JSON if available)
  3. Training vs validation loss curve (same figure as accuracy)
  4. Confusion matrix per model

Prints:
  - Test accuracy (and other metrics) for each model
  - Best model by accuracy
  - Overall project accuracy (mean accuracy across evaluated models)

Usage:
    python -m evaluation.evaluate_all_models

Output directory:
    visualizations/evaluation/
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.evaluation_metrics import (
    compute_classification_metrics,
    compute_confusion,
    compute_roc_curve,
)
from evaluation.plot_utils import (
    save_training_curves_to_file,
    save_confusion_matrix_to_file,
    save_roc_curve_to_file,
    save_multi_model_roc_curves,
)
from preprocessing.preprocessing_utils import get_image_size
from training.config import TEST_DIR, CLASS_NAMES, SAVED_MODELS_DIR

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "visualizations", "evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


def collect_predictions(
    model: tf.keras.Model, test_ds: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    for batch_x, batch_y in test_ds:
        y_true_list.append(np.argmax(batch_y.numpy(), axis=1))
        y_pred_list.append(model.predict(batch_x, verbose=0))
    y_true = np.concatenate(y_true_list, axis=0)
    y_pred_probs = np.concatenate(y_pred_list, axis=0)
    return y_true, y_pred_probs


def try_load_full_model(paths: list[str]) -> tf.keras.Model | None:
    for p in paths:
        if not os.path.isfile(p):
            continue
        try:
            return tf.keras.models.load_model(p)
        except Exception:
            continue
    return None


def try_load_weights(
    build_fn: Callable[[float], tf.keras.Model], weights_path: str
) -> tf.keras.Model | None:
    if not os.path.isfile(weights_path):
        return None
    try:
        model = build_fn(learning_rate=1e-4)
        model.load_weights(weights_path)
        return model
    except Exception:
        return None


@dataclass
class ModelSpec:
    key: str
    display_name: str
    build_fn: Callable[[float], tf.keras.Model]
    full_model_filenames: list[str]
    weights_filename: str | None


def get_model_specs() -> list[ModelSpec]:
    from models import (
        build_efficientnetb0_model,
        build_resnet50_model,
        build_vgg16_model,
        build_densenet121_model,
        build_custom_cnn,
    )

    sm = SAVED_MODELS_DIR
    return [
        ModelSpec(
            key="efficientnetb0",
            display_name="EfficientNetB0",
            build_fn=build_efficientnetb0_model,
            full_model_filenames=[
                "efficientnetb0_manual_best_full.h5",
                "efficientnetb0_best_val_loss.h5",
                "efficientnetb0_final.h5",
                "efficientnetb0_complete.h5",
            ],
            weights_filename="efficientnetb0_weights.h5",
        ),
        ModelSpec(
            key="resnet50",
            display_name="ResNet50",
            build_fn=build_resnet50_model,
            full_model_filenames=["resnet50_final.h5", "resnet50_best_val_loss.h5"],
            weights_filename="resnet50_weights.h5",
        ),
        ModelSpec(
            key="vgg16",
            display_name="VGG16",
            build_fn=build_vgg16_model,
            full_model_filenames=["vgg16_final.h5", "vgg16_best_val_loss.h5"],
            weights_filename="vgg16_weights.h5",
        ),
        ModelSpec(
            key="densenet121",
            display_name="DenseNet121",
            build_fn=build_densenet121_model,
            full_model_filenames=["densenet121_final.h5", "densenet121_best_val_loss.h5"],
            weights_filename="densenet121_weights.h5",
        ),
        ModelSpec(
            key="custom",
            display_name="Custom CNN",
            build_fn=build_custom_cnn,
            full_model_filenames=["custom_final.h5", "customcnn_final.h5", "custom_best_val_loss.h5"],
            weights_filename="customcnn_weights.h5",
        ),
    ]


def load_model_for_spec(spec: ModelSpec) -> tuple[tf.keras.Model | None, str]:
    """Returns (model, source_description)."""
    full_paths = [os.path.join(SAVED_MODELS_DIR, f) for f in spec.full_model_filenames]
    m = try_load_full_model(full_paths)
    if m is not None:
        loaded_name = next(
            (
                f
                for f in spec.full_model_filenames
                if os.path.isfile(os.path.join(SAVED_MODELS_DIR, f))
            ),
            "checkpoint",
        )
        return m, f"full model ({loaded_name})"

    if spec.weights_filename:
        wp = os.path.join(SAVED_MODELS_DIR, spec.weights_filename)
        m = try_load_weights(spec.build_fn, wp)
        if m is not None:
            return m, f"weights ({spec.weights_filename})"

    return None, "not found"


def load_training_history(spec: ModelSpec) -> dict[str, Any] | None:
    path = os.path.join(SAVED_MODELS_DIR, f"{spec.key}_history.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("history") or data
    except Exception:
        return None


def evaluate_all(batch_size: int = 32) -> None:
    test_ds = load_test_dataset(batch_size=batch_size)
    specs = get_model_specs()

    results: list[dict[str, Any]] = []
    roc_bundle: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    print("=" * 72)
    print("NeuroVision — Evaluate all models")
    print(f"Test data: {TEST_DIR}")
    print(f"Output plots: {OUTPUT_DIR}")
    print("=" * 72)

    for spec in specs:
        model, source = load_model_for_spec(spec)
        prefix = os.path.join(OUTPUT_DIR, spec.key)

        if model is None:
            print(f"\n[{spec.display_name}] SKIPPED — no checkpoint found.")
            results.append(
                {
                    "display_name": spec.display_name,
                    "key": spec.key,
                    "skipped": True,
                    "accuracy": None,
                }
            )
            continue

        print(f"\n[{spec.display_name}] Loaded: {source}")
        y_true, y_probs = collect_predictions(model, test_ds)
        metrics = compute_classification_metrics(y_true, y_probs)
        cm = compute_confusion(y_true, y_probs)
        fpr, tpr, _ = compute_roc_curve(y_true, y_probs)

        acc = metrics["accuracy"]
        roc_auc = metrics["roc_auc"]

        # 1. ROC
        save_roc_curve_to_file(
            fpr,
            tpr,
            roc_auc,
            f"{prefix}_roc_curve.png",
            title=f"ROC — {spec.display_name}",
        )
        roc_bundle.append((spec.display_name, fpr, tpr, float(roc_auc)))

        # 4. Confusion matrix
        save_confusion_matrix_to_file(
            cm,
            list(CLASS_NAMES),
            f"{prefix}_confusion_matrix.png",
            title=f"Confusion Matrix — {spec.display_name}",
        )

        # 2 & 3. Training / validation accuracy & loss
        hist = load_training_history(spec)
        if hist:
            save_training_curves_to_file(
                hist,
                f"{prefix}_accuracy_loss_curves.png",
                title=spec.display_name,
            )
            print(f"  Saved training curves from {spec.key}_history.json")
        else:
            print(
                f"  No history file ({spec.key}_history.json) — skip accuracy/loss curves."
            )

        print(f"  Accuracy:  {acc:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1_score']:.4f}")

        results.append(
            {
                "display_name": spec.display_name,
                "key": spec.key,
                "skipped": False,
                "accuracy": acc,
                "metrics": metrics,
                "source": source,
            }
        )

    # Combined ROC
    if roc_bundle:
        save_multi_model_roc_curves(
            roc_bundle,
            os.path.join(OUTPUT_DIR, "all_models_roc_comparison.png"),
            title="ROC Curves — All Evaluated Models",
        )

    # Summary
    evaluated = [r for r in results if not r.get("skipped")]
    skipped = [r for r in results if r.get("skipped")]

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    if not evaluated:
        print("No models could be loaded. Train and save models under saved_models/ first.")
        print("Example: python -m training.train_single_model --model efficientnetb0 --epochs 10")
        return

    accuracies = [r["accuracy"] for r in evaluated]
    overall_mean_acc = float(np.mean(accuracies))

    print("\nAccuracy per model (test set):")
    for r in evaluated:
        print(f"  • {r['display_name']:<18} {r['accuracy']:.4f}  ({r['accuracy']*100:.2f}%)")

    best = max(evaluated, key=lambda x: x["accuracy"])
    print(f"\nBest model (by test accuracy): {best['display_name']}")
    print(f"  Test accuracy: {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")

    print(f"\nOverall project accuracy (mean of evaluated models): {overall_mean_acc:.4f} ({overall_mean_acc*100:.2f}%)")
    print("  (Interpretation: average test accuracy across all models you successfully evaluated.)")

    if skipped:
        print("\nSkipped (no weights found):")
        for r in skipped:
            print(f"  • {r['display_name']}")

    # Save summary JSON
    summary_path = os.path.join(OUTPUT_DIR, "evaluation_summary.json")
    out_json = {
        "per_model": [
            {
                "name": r["display_name"],
                "key": r["key"],
                "skipped": r.get("skipped", False),
                "accuracy": r.get("accuracy"),
                "metrics": r.get("metrics"),
            }
            for r in results
        ],
        "best_model": best["display_name"] if evaluated else None,
        "best_accuracy": best["accuracy"] if evaluated else None,
        "overall_project_accuracy_mean": overall_mean_acc if evaluated else None,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSummary JSON: {summary_path}")
    print("Plots saved under:", OUTPUT_DIR)
    print("=" * 72)


if __name__ == "__main__":
    evaluate_all()
