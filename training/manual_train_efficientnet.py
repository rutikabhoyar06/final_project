"""
manual_train_efficientnet.py
----------------------------
Custom training loop for EfficientNetB0 to avoid Keras `model.fit`
deepcopy/pickling issues in this environment.

Usage:
    python -m training.manual_train_efficientnet --epochs 10 --lr 1e-4
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import tensorflow as tf

from models import build_efficientnetb0_model
from training.train_utils import get_datasets, compute_class_weights
from training.config import SAVED_MODELS_DIR


def train_one_epoch(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    optimizer: tf.keras.optimizers.Optimizer,
    loss_fn: tf.keras.losses.Loss,
    class_weight: Dict[int, float],
) -> Tuple[float, float]:
    """
    Run one training epoch with a manual GradientTape loop.

    Returns
    -------
    (mean_loss, accuracy)
    """
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in train_ds:
        batch_size = tf.shape(batch_y)[0]
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
            # Compute per-sample weights from class_weight
            class_indices = tf.argmax(batch_y, axis=1)
            sample_weights = tf.gather(
                [class_weight[0], class_weight[1]], class_indices
            )
            loss = loss_fn(batch_y, logits, sample_weight=sample_weights)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        preds = tf.argmax(logits, axis=1)
        correct = tf.reduce_sum(
            tf.cast(tf.equal(preds, class_indices), dtype=tf.int32)
        )

        total_loss += float(loss) * int(batch_size)
        total_correct += int(correct)
        total_samples += int(batch_size)

    mean_loss = total_loss / max(total_samples, 1)
    acc = total_correct / max(total_samples, 1)
    return mean_loss, acc


def evaluate(
    model: tf.keras.Model, ds: tf.data.Dataset
) -> Tuple[float, float]:
    """
    Evaluate loss and accuracy on a dataset.
    """
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in ds:
        logits = model(batch_x, training=False)
        loss = loss_fn(batch_y, logits)

        preds = tf.argmax(logits, axis=1)
        class_indices = tf.argmax(batch_y, axis=1)
        correct = tf.reduce_sum(
            tf.cast(tf.equal(preds, class_indices), dtype=tf.int32)
        )

        batch_size = tf.shape(batch_y)[0]
        total_loss += float(loss) * int(batch_size)
        total_correct += int(correct)
        total_samples += int(batch_size)

    mean_loss = total_loss / max(total_samples, 1)
    acc = total_correct / max(total_samples, 1)
    return mean_loss, acc


def manual_train(epochs: int = 10, learning_rate: float = 1e-4):
    train_ds, val_ds, test_ds = get_datasets()

    model = build_efficientnetb0_model(learning_rate=learning_rate)
    # Recompile with a simple optimizer/loss (we won't use model.fit)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()

    class_weights = compute_class_weights()
    print(f"Using class weights: {class_weights}")

    best_val_loss = float("inf")
    # We save only weights during training to avoid deepcopy/pickling issues
    # with full-model HDF5 saving in this environment.
    best_weights_path = os.path.join(
        SAVED_MODELS_DIR, "efficientnetb0_manual_best.weights.h5"
    )

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss, train_acc = train_one_epoch(
            model, train_ds, optimizer, loss_fn, class_weights
        )
        val_loss, val_acc = evaluate(model, val_ds)

        print(
            f"  train_loss={train_loss:.4f}, train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_weights(best_weights_path)
            print(f"  Saved new best weights to {best_weights_path}")

    # Final test evaluation using best weights
    if os.path.isfile(best_weights_path):
        model.load_weights(best_weights_path)

    test_loss, test_acc = evaluate(model, test_ds)
    print(f"\nTest performance: loss={test_loss:.4f}, acc={test_acc:.4f}")

    # Save final weights (full-model saving is handled by a separate utility)
    final_weights_path = os.path.join(
        SAVED_MODELS_DIR, "efficientnetb0_manual_final.weights.h5"
    )
    model.save_weights(final_weights_path)
    print(f"Final weights saved to {final_weights_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual training loop for EfficientNetB0."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    manual_train(epochs=args.epochs, learning_rate=args.lr)

