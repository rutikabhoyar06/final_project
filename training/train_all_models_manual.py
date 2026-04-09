"""
train_all_models_manual.py
---------------------------
Train all models one by one using manual training loop to avoid Keras deepcopy issues.

Models:
1. EfficientNetB0
2. ResNet50
3. VGG16
4. DenseNet121
5. Custom CNN
"""

from __future__ import annotations

import os
# Disable multiprocessing on Windows
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '1'

from typing import Dict, Tuple

import tensorflow as tf

from models import (
    build_efficientnetb0_model,
    build_resnet50_model,
    build_vgg16_model,
    build_densenet121_model,
    build_custom_cnn,
)
from training.train_utils import compute_class_weights
from training.config import SAVED_MODELS_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, CLASS_NAMES
from preprocessing.custom_dataset_loader import create_dataset_from_directory


def train_one_epoch(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    optimizer: tf.keras.optimizers.Optimizer,
    loss_fn: tf.keras.losses.Loss,
    class_weight: Dict[int, float],
) -> Tuple[float, float]:
    """Run one training epoch."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in train_ds:
        batch_size = tf.shape(batch_y)[0]
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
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
    """Evaluate loss and accuracy."""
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


def train_model(
    model_name: str,
    build_fn,
    epochs: int = 20,
    learning_rate: float = 1e-4,
) -> Dict[str, float]:
    """
    Train a single model and return test metrics.
    
    Returns dict with: train_acc, val_acc, test_acc, test_loss
    """
    print(f"\n{'='*80}")
    print(f"Training {model_name}")
    print(f"{'='*80}")
    
    # Load datasets using custom loader (avoids Windows multiprocessing issues)
    print("Loading datasets...")
    train_ds = create_dataset_from_directory(TRAIN_DIR, batch_size=32, shuffle=True, class_names=CLASS_NAMES)
    val_ds = create_dataset_from_directory(VAL_DIR, batch_size=32, shuffle=False, class_names=CLASS_NAMES)
    test_ds = create_dataset_from_directory(TEST_DIR, batch_size=32, shuffle=False, class_names=CLASS_NAMES)
    print("Datasets loaded successfully!")
    model = build_fn(learning_rate=learning_rate)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    class_weights = compute_class_weights()
    
    print(f"Model: {model_name}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Class weights: {class_weights}")
    
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_model_path = os.path.join(
        SAVED_MODELS_DIR, f"{model_name.lower()}_best.h5"
    )
    
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_ds, optimizer, loss_fn, class_weights
        )
        val_loss, val_acc = evaluate(model, val_ds)
        
        print(
            f"Epoch {epoch}/{epochs} - "
            f"Train: loss={train_loss:.4f}, acc={train_acc:.4f} | "
            f"Val: loss={val_loss:.4f}, acc={val_acc:.4f}"
        )
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            # Save weights only to avoid deepcopy issues
            model.save_weights(best_model_path.replace('.h5', '_weights.h5'))
            print(f"  -> New best model (val_loss={val_loss:.4f}, val_acc={val_acc:.4f})")
    
    # Load best weights and evaluate on test set
    print(f"\nLoading best model weights...")
    model.load_weights(best_model_path.replace('.h5', '_weights.h5'))
    
    test_loss, test_acc = evaluate(model, test_ds)
    print(f"\n{'='*80}")
    print(f"{model_name} - Final Results:")
    print(f"  Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"{'='*80}\n")
    
    # Save final model (try to save full model, but if it fails, at least we have weights)
    final_path = os.path.join(SAVED_MODELS_DIR, f"{model_name.lower()}_final.h5")
    try:
        model.save(final_path)
        print(f"Model saved to: {final_path}")
    except Exception as e:
        print(f"Warning: Could not save full model ({e}), but weights are saved")
    
    return {
        "model_name": model_name,
        "val_acc": float(best_val_acc),
        "test_acc": float(test_acc),
        "test_loss": float(test_loss),
    }


def main():
    """Train all models sequentially."""
    epochs = 20
    learning_rate = 1e-4
    
    models_to_train = [
        ("EfficientNetB0", build_efficientnetb0_model),
        ("ResNet50", build_resnet50_model),
        ("VGG16", build_vgg16_model),
        ("DenseNet121", build_densenet121_model),
        ("CustomCNN", build_custom_cnn),
    ]
    
    results = []
    
    for model_name, build_fn in models_to_train:
        try:
            metrics = train_model(model_name, build_fn, epochs=epochs, learning_rate=learning_rate)
            results.append(metrics)
        except Exception as e:
            print(f"\nERROR training {model_name}: {e}\n")
            results.append({
                "model_name": model_name,
                "val_acc": 0.0,
                "test_acc": 0.0,
                "test_loss": float('inf'),
                "error": str(e),
            })
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Val Acc':<12} {'Test Acc':<12} {'Test Loss':<12}")
    print("-"*80)
    for r in results:
        if "error" in r:
            print(f"{r['model_name']:<20} {'ERROR':<12} {'ERROR':<12} {'ERROR':<12}")
        else:
            print(
                f"{r['model_name']:<20} "
                f"{r['val_acc']*100:>6.2f}%     "
                f"{r['test_acc']*100:>6.2f}%     "
                f"{r['test_loss']:>10.4f}"
            )
    print("="*80)
    
    # Find best model
    valid_results = [r for r in results if "error" not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['test_acc'])
        print(f"\nBest Model: {best['model_name']} with Test Accuracy: {best['test_acc']*100:.2f}%")
    
    return results


if __name__ == "__main__":
    main()
