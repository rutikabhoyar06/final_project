"""
High-accuracy DenseNet121 training (Glaucoma vs Normal).

Features (configurable via CLI):
- Progressive backbone unfreezing (3 phases)
- Balanced / strong / standard augmentation
- Optional minority oversampling + class weights
- Mixed precision (float16 compute, float32 softmax)
- AdamW + cosine decay in fine-tune phases
- Early stopping with min_delta, tuned patience
- Weight-only checkpoints

Target ~85%+ test accuracy depends on **data** (size, balance, label quality).

Usage:
    python -m training.train_high_accuracy
    python -m training.train_high_accuracy --aug balanced --balanced-train --mixed-precision

Then:
    python -m training.export_high_accuracy_model

See README / docstring at bottom for limits below 85% accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

from models import build_densenet121_transfer_model
from training.config import SAVED_MODELS_DIR, CLASS_NAMES
from training.train_utils import (
    compute_class_weights,
    get_datasets,
    get_oversampled_train_dataset,
    print_split_statistics,
)

BEST_WEIGHTS = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_best.weights.h5")
FINAL_WEIGHTS = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_final.weights.h5")
HISTORY_JSON = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_history.json")
MODEL_BUILD_CONFIG = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_model_config.json")
FINAL_ACCURACY_PNG = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_final_accuracy.png")
TRAINING_CURVES_PNG = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_accuracy_loss_curves.png")


def _set_backbone_trainable_last_n(
    model: tf.keras.Model, trainable_last: int, freeze_bn: bool = True
) -> None:
    """Unfreeze only the last ``trainable_last`` layers of DenseNet121; freeze the rest."""
    bb = model.get_layer("densenet121_backbone")
    bb.trainable = True
    for layer in bb.layers:
        if freeze_bn and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = False
    for layer in bb.layers[-trainable_last:]:
        if freeze_bn and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def _freeze_entire_backbone(model: tf.keras.Model, freeze_bn: bool = True) -> None:
    bb = model.get_layer("densenet121_backbone")
    bb.trainable = False
    for layer in bb.layers:
        # Freezing BN improves stability when batch sizes are modest.
        if freeze_bn and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = False


def _dataset_cardinality(ds: tf.data.Dataset) -> int | None:
    """Return number of batches if known; unknown / infinite -> None."""
    try:
        n = ds.cardinality()
    except Exception:
        n = tf.data.experimental.cardinality(ds)
    try:
        v = int(n.numpy())
    except Exception:
        return None
    if v < 0:
        return None
    return v


def _optimize_datasets(
    train_ds: tf.data.Dataset, val_ds: tf.data.Dataset, test_ds: tf.data.Dataset
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    try:
        train_ds = train_ds.cache()
    except Exception:
        pass
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds


def _maybe_set_mixed_precision(enable: bool) -> None:
    if not enable:
        return
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision: mixed_float16 (Dense last layer uses float32).")
    except Exception as e:
        print(f"Mixed precision not enabled: {e}")


def _build_optimizer(
    lr: float,
    use_cosine: bool,
    train_ds: tf.data.Dataset,
    phase_epochs: int,
    weight_decay: float = 1e-4,
    clipnorm: float | None = 1.0,
):
    batches = _dataset_cardinality(train_ds)
    if use_cosine and batches and phase_epochs > 0:
        steps = max(batches * phase_epochs, 1)
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr,
            decay_steps=steps,
            alpha=0.08,
        )
        lr_or_sched = schedule
        lr_is_schedule = True
    elif (not use_cosine) and batches and phase_epochs > 1:
        # "Step-like" decay using staircase ExponentialDecay.
        # Helps when cosine isn't used (requested: cosine or step decay).
        half_steps = max(int(batches * max(1, phase_epochs // 2)), 1)
        lr_or_sched = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=lr,
            decay_steps=half_steps,
            decay_rate=0.5,
            staircase=True,
        )
        lr_is_schedule = True
    else:
        lr_or_sched = lr
        lr_is_schedule = False
    try:
        opt = tf.keras.optimizers.AdamW(
            learning_rate=lr_or_sched, weight_decay=weight_decay, clipnorm=clipnorm
        )
        return opt, lr_is_schedule
    except Exception:
        opt = tf.keras.optimizers.Adam(
            learning_rate=lr_or_sched, clipnorm=clipnorm
        )
        return opt, lr_is_schedule


def _compile_model(
    model: tf.keras.Model,
    lr: float,
    use_focal_loss: bool,
    use_cosine: bool,
    train_ds: tf.data.Dataset,
    phase_epochs: int,
    label_smoothing: float,
    focal_alpha: float,
    focal_gamma: float,
) -> bool:
    opt, lr_is_schedule = _build_optimizer(lr, use_cosine, train_ds, phase_epochs)

    ce_loss = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=label_smoothing
    )

    if not use_focal_loss:
        model.compile(optimizer=opt, loss=ce_loss, metrics=["accuracy"])
        return

    # Focal loss with a NaN/Inf-safe fallback to standard CE.
    try:
        focal_loss = tf.keras.losses.CategoricalFocalCrossentropy(
            alpha=focal_alpha, gamma=focal_gamma
        )
    except Exception:
        focal_loss = None

    if focal_loss is None:
        model.compile(optimizer=opt, loss=ce_loss, metrics=["accuracy"])
        return

    class NanSafeLoss(tf.keras.losses.Loss):
        def __init__(self, primary: tf.keras.losses.Loss, fallback: tf.keras.losses.Loss):
            super().__init__(name="nan_safe_loss")
            self.primary = primary
            self.fallback = fallback

        def call(self, y_true, y_pred):
            primary_val = self.primary(y_true, y_pred)
            fallback_val = self.fallback(y_true, y_pred)
            finite_mask = tf.math.is_finite(primary_val)
            return tf.where(finite_mask, primary_val, fallback_val)

    loss_fn = NanSafeLoss(focal_loss, ce_loss)
    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])
    return lr_is_schedule


def _fit_callbacks(
    patience: int, min_delta: float, enable_reduce_lr: bool
) -> list[callbacks.Callback]:
    cbs: list[callbacks.Callback] = [
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            BEST_WEIGHTS,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]
    if enable_reduce_lr:
        cbs.insert(
            1,
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(4, patience // 3),
                min_lr=1e-9,
                verbose=1,
            ),
        )
    return cbs


def _merge_histories(hists: list) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for h in hists:
        for k, v in h.history.items():
            out.setdefault(k, []).extend(float(x) for x in v)
    return out


def train(
    phase1_epochs: int = 26,
    phase2_epochs: int = 15,
    phase3_epochs: int = 15,
    phase1_lr: float = 7e-5,
    phase2_lr: float = 8e-6,
    phase3_lr: float = 2.2e-6,
    unfreeze_layers_p2: int = 60,
    unfreeze_layers_p3: int = 140,
    batch_size: int = 12,
    use_focal_loss: bool = True,
    aug_mode: str = "balanced",
    balanced_train: bool = False,
    mixed_precision: bool = True,
    cosine_finetune: bool = True,
    freeze_bn: bool = True,
    label_smoothing: float = 0.04,
    head_dropout1: float = 0.48,
    head_dropout2: float = 0.38,
    dense_l2: float = 1.5e-4,
) -> None:
    print("=== Split statistics (verify stratification) ===\n")
    print_split_statistics()
    print()

    _maybe_set_mixed_precision(mixed_precision)

    if balanced_train:
        print("Using class-balanced oversampled training set (equal n per class).\n")
        train_ds = get_oversampled_train_dataset(batch_size)
        _, val_ds, test_ds = get_datasets(batch_size=batch_size)
        class_weights: dict[int, float] | None = {0: 1.0, 1: 1.0}
    else:
        train_ds, val_ds, test_ds = get_datasets(batch_size=batch_size)
        class_weights = compute_class_weights()
        print("Class weights:", class_weights)

    train_ds, val_ds, test_ds = _optimize_datasets(train_ds, val_ds, test_ds)

    label_smooth = float(label_smoothing)
    aug_kw: dict[str, Any] = {"augmentation_mode": aug_mode, "strong_augmentation": False}

    build_config = {
        "augmentation_mode": aug_mode,
        "strong_augmentation": False,
        "head_dropout1": head_dropout1,
        "head_dropout2": head_dropout2,
        "dense_l2": dense_l2,
        "use_focal_loss": use_focal_loss,
        "label_smoothing": label_smooth,
        "dense_units": 256,
    }
    with open(MODEL_BUILD_CONFIG, "w", encoding="utf-8") as f:
        json.dump(build_config, f, indent=2)
    print(f"Wrote model build config to {MODEL_BUILD_CONFIG}\n")

    print(f"\n=== Phase 1: frozen backbone (epochs={phase1_epochs}, lr={phase1_lr}) ===\n")
    model = build_densenet121_transfer_model(
        learning_rate=phase1_lr,
        train_base=False,
        label_smoothing=label_smooth,
        use_focal_loss=use_focal_loss,
        head_dropout1=head_dropout1,
        head_dropout2=head_dropout2,
        dense_l2=dense_l2,
        focal_alpha=0.25,
        focal_gamma=2.0,
        **aug_kw,
    )
    _freeze_entire_backbone(model, freeze_bn=freeze_bn)

    lr_is_schedule_p1 = _compile_model(
        model,
        phase1_lr,
        use_focal_loss,
        cosine_finetune,
        train_ds,
        phase1_epochs,
        label_smoothing=label_smooth,
        focal_alpha=0.25,
        focal_gamma=2.0,
    )

    hists: list = []
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=phase1_epochs,
        callbacks=_fit_callbacks(
            patience=14, min_delta=0.0015, enable_reduce_lr=not lr_is_schedule_p1
        ),
        class_weight=class_weights,
        verbose=1,
    )
    hists.append(h1)

    print(
        f"\n=== Phase 2: unfreeze last {unfreeze_layers_p2} backbone layers "
        f"(epochs={phase2_epochs}, lr={phase2_lr}) ===\n"
    )
    _set_backbone_trainable_last_n(model, unfreeze_layers_p2, freeze_bn=freeze_bn)
    lr_is_schedule_p2 = _compile_model(
        model,
        phase2_lr,
        use_focal_loss,
        cosine_finetune,
        train_ds,
        phase2_epochs,
        label_smoothing=label_smooth,
        focal_alpha=0.25,
        focal_gamma=2.0,
    )
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=len(h1.history["loss"]),
        epochs=len(h1.history["loss"]) + phase2_epochs,
        callbacks=_fit_callbacks(
            patience=11, min_delta=0.001, enable_reduce_lr=not lr_is_schedule_p2
        ),
        class_weight=class_weights,
        verbose=1,
    )
    hists.append(h2)

    print(
        f"\n=== Phase 3: unfreeze last {unfreeze_layers_p3} backbone layers "
        f"(epochs={phase3_epochs}, lr={phase3_lr}) ===\n"
    )
    _set_backbone_trainable_last_n(model, unfreeze_layers_p3, freeze_bn=freeze_bn)
    lr_is_schedule_p3 = _compile_model(
        model,
        phase3_lr,
        use_focal_loss,
        cosine_finetune,
        train_ds,
        phase3_epochs,
        label_smoothing=label_smooth,
        focal_alpha=0.25,
        focal_gamma=2.0,
    )
    ep = len(h1.history["loss"]) + len(h2.history["loss"])
    h3 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=ep,
        epochs=ep + phase3_epochs,
        callbacks=_fit_callbacks(
            patience=9, min_delta=0.0008, enable_reduce_lr=not lr_is_schedule_p3
        ),
        class_weight=class_weights,
        verbose=1,
    )
    hists.append(h3)

    merged = _merge_histories(hists)

    if os.path.isfile(BEST_WEIGHTS):
        model.load_weights(BEST_WEIGHTS)

    model.save_weights(FINAL_WEIGHTS)
    print(f"\nSaved final weights to {FINAL_WEIGHTS}")

    print("\n=== Test set evaluation ===\n")
    test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)
    print("Test metrics:", test_metrics)

    acc = float(test_metrics.get("accuracy", 0.0))
    print(f"\n*** Test accuracy: {acc*100:.2f}% ***")

    # Save a simple "final accuracy" guide image.
    try:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(7, 4))
        ax = fig.add_subplot(111)
        ax.axis("off")
        title = "DenseNet121 Test Accuracy"
        ax.text(0.5, 0.78, title, ha="center", va="center", fontsize=16, fontweight="bold")
        ax.text(
            0.5,
            0.45,
            f"{acc*100:.2f}%",
            ha="center",
            va="center",
            fontsize=44,
            fontweight="bold",
        )
        ax.text(
            0.5,
            0.22,
            "Target: >= 85% (example)",
            ha="center",
            va="center",
            fontsize=13,
        )
        fig.savefig(FINAL_ACCURACY_PNG, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved final accuracy image to {FINAL_ACCURACY_PNG}")
    except Exception as e:
        print(f"[WARN] Could not save final accuracy image: {e}")
    
    # Deeper evaluation: confusion matrix, ROC, classification report
    try:
        from evaluation.evaluation_metrics import (
            compute_classification_metrics,
            compute_confusion,
            compute_roc_curve,
        )
        from evaluation.plot_utils import (
            save_confusion_matrix_to_file,
            save_roc_curve_to_file,
        )
        from sklearn.metrics import classification_report

        y_true_list: list[np.ndarray] = []
        y_prob_list: list[np.ndarray] = []
        for batch_x, batch_y in test_ds:
            y_true_list.append(np.argmax(batch_y.numpy(), axis=1))
            y_prob_list.append(model.predict(batch_x, verbose=0))
        y_true = np.concatenate(y_true_list, axis=0)
        y_probs = np.concatenate(y_prob_list, axis=0)

        metrics = compute_classification_metrics(y_true, y_probs)
        cm = compute_confusion(y_true, y_probs)
        fpr, tpr, _ = compute_roc_curve(y_true, y_probs)

        eval_prefix = os.path.join(
            SAVED_MODELS_DIR, "densenet121_high_acc_test_eval"
        )
        save_confusion_matrix_to_file(
            cm,
            class_names=list(CLASS_NAMES),
            out_path=f"{eval_prefix}_confusion_matrix.png",
            title="DenseNet121 Test Confusion Matrix",
        )
        save_roc_curve_to_file(
            fpr,
            tpr,
            roc_auc=metrics["roc_auc"],
            out_path=f"{eval_prefix}_roc_curve.png",
            title="DenseNet121 Test ROC Curve",
        )

        y_pred = np.argmax(y_probs, axis=1)
        report = classification_report(
            y_true,
            y_pred,
            target_names=list(CLASS_NAMES),
            digits=4,
        )
        print("\nClassification report (test):\n")
        print(report)
        with open(f"{eval_prefix}_classification_report.txt", "w", encoding="utf-8") as f:
            f.write(report)

        combined = {
            "keras_evaluate_metrics": {k: float(v) for k, v in test_metrics.items()},
            "sklearn_metrics": {k: float(v) for k, v in metrics.items()},
            "class_names": list(CLASS_NAMES),
        }
        with open(f"{eval_prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2)
        print(f"\nSaved test evaluation plots/reports under: {SAVED_MODELS_DIR}")
    except Exception as e:
        print(f"\n[WARN] Deeper evaluation skipped due to: {e}")

    if acc < 0.85:
        print("\n" + "=" * 60)
        print("Below 85% accuracy — common limiting factors:")
        print("  • Too few images per class (add data; the test split is small)")
        print("  • Label noise or wrong folder names (glaucoma vs normal)")
        print("  • Train/val/test domain shift (different camera/processing)")
        print("  • Imbalance: try `--balanced-train` (or rely on class weights)")
        print("  • Over-augmentation: try `--aug standard`")
        print("  • Underfitting: increase `--phase2_epochs/--phase3_epochs` or `--unfreeze_p3`")
        print("  • Overfitting: reduce dropout/L2 or try fewer unfreezed layers")
        print("=" * 60)

    with open(HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": "densenet121_transfer_high_acc",
                "history": {k: [float(x) for x in v] for k, v in merged.items()},
                "test_metrics": {k: float(v) for k, v in test_metrics.items()},
                "class_names": list(CLASS_NAMES),
            },
            f,
            indent=2,
        )
    print(f"History saved to {HISTORY_JSON}")
    shutil.copy(HISTORY_JSON, os.path.join(SAVED_MODELS_DIR, "densenet121_history.json"))

    # Save accuracy/loss curves for guide/report.
    try:
        from evaluation.plot_utils import save_training_curves_to_file

        save_training_curves_to_file(
            history=merged,
            out_path=TRAINING_CURVES_PNG,
            title="DenseNet121 High-Acc Training",
        )
        print(f"Saved training curves image to {TRAINING_CURVES_PNG}")
    except Exception as e:
        print(f"[WARN] Could not save training curves: {e}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1_epochs", type=int, default=26)
    p.add_argument("--phase2_epochs", type=int, default=15)
    p.add_argument("--phase3_epochs", type=int, default=15)
    p.add_argument("--phase1_lr", type=float, default=7e-5)
    p.add_argument("--phase2_lr", type=float, default=8e-6)
    p.add_argument("--phase3_lr", type=float, default=2.2e-6)
    p.add_argument("--unfreeze_p2", type=int, default=60, help="Layers to unfreeze in phase 2")
    p.add_argument("--unfreeze_p3", type=int, default=140, help="Layers to unfreeze in phase 3")
    p.add_argument("--batch_size", type=int, default=12)
    p.add_argument("--no-focal", action="store_true")
    p.add_argument(
        "--aug",
        choices=("strong", "balanced", "standard"),
        default="balanced",
        help="Augmentation strength (balanced recommended for 85%%+ target).",
    )
    p.add_argument(
        "--balanced-train",
        action="store_true",
        help="Oversample minority class to equal counts per epoch.",
    )
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument("--no-cosine", action="store_true", help="Fixed LR per phase (no cosine decay)")
    p.add_argument("--no-freeze-bn", action="store_true", help="Allow BatchNorm layers to train during fine-tuning")
    p.add_argument("--label_smoothing", type=float, default=0.04)
    p.add_argument("--head_dropout1", type=float, default=0.48)
    p.add_argument("--head_dropout2", type=float, default=0.38)
    p.add_argument("--dense_l2", type=float, default=1.5e-4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        phase3_epochs=args.phase3_epochs,
        phase1_lr=args.phase1_lr,
        phase2_lr=args.phase2_lr,
        phase3_lr=args.phase3_lr,
        unfreeze_layers_p2=args.unfreeze_p2,
        unfreeze_layers_p3=args.unfreeze_p3,
        batch_size=args.batch_size,
        use_focal_loss=not args.no_focal,
        aug_mode=args.aug,
        balanced_train=args.balanced_train,
        mixed_precision=not args.no_mixed_precision,
        cosine_finetune=not args.no_cosine,
        freeze_bn=not args.no_freeze_bn,
        label_smoothing=args.label_smoothing,
        head_dropout1=args.head_dropout1,
        head_dropout2=args.head_dropout2,
        dense_l2=args.dense_l2,
    )
