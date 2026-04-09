"""
Quick training script to train EfficientNetB0 and export it immediately for use.

This script trains the model for a few epochs and exports it as a full model
that can be loaded by Streamlit.

Usage:
    python -m training.train_and_export_now
"""

from __future__ import annotations

import os
import tensorflow as tf

from models import build_efficientnetb0_model
from training.train_utils import get_datasets, compute_class_weights
from training.config import SAVED_MODELS_DIR


def train_and_export(epochs: int = 5):
    """Train EfficientNetB0 and export as full model."""
    print("=" * 80)
    print("Training EfficientNetB0 for Glaucoma Detection")
    print("=" * 80)
    
    print("\nLoading datasets...")
    train_ds, val_ds, test_ds = get_datasets(batch_size=32)
    print("Datasets loaded successfully!")
    
    print("\nBuilding model...")
    model = build_efficientnetb0_model(learning_rate=1e-4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    
    class_weights = compute_class_weights()
    print(f"Class weights: {class_weights}")
    
    print(f"\nTraining for {epochs} epochs...")
    best_val_loss = float("inf")
    best_weights_path = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_quick_best.weights.h5")
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        
        # Training
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch_x, batch_y in train_ds:
            batch_size = tf.shape(batch_y)[0]
            with tf.GradientTape() as tape:
                logits = model(batch_x, training=True)
                class_indices = tf.argmax(batch_y, axis=1)
                sample_weights = tf.gather(
                    [class_weights[0], class_weights[1]], class_indices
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
        
        train_loss = total_loss / max(total_samples, 1)
        train_acc = total_correct / max(total_samples, 1)
        
        # Validation
        val_loss = 0.0
        val_correct = 0
        val_samples = 0
        
        for batch_x, batch_y in val_ds:
            logits = model(batch_x, training=False)
            loss = loss_fn(batch_y, logits)
            preds = tf.argmax(logits, axis=1)
            class_indices = tf.argmax(batch_y, axis=1)
            correct = tf.reduce_sum(
                tf.cast(tf.equal(preds, class_indices), dtype=tf.int32)
            )
            
            batch_size = tf.shape(batch_y)[0]
            val_loss += float(loss) * int(batch_size)
            val_correct += int(correct)
            val_samples += int(batch_size)
        
        val_loss = val_loss / max(val_samples, 1)
        val_acc = val_correct / max(val_samples, 1)
        
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.4f}")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_weights(best_weights_path)
            print(f"  ✓ Saved best weights (val_loss={val_loss:.4f})")
    
    # Load best weights
    print(f"\nLoading best weights from {best_weights_path}...")
    model.load_weights(best_weights_path)
    
    # Export full model
    output_path = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_manual_best_full.h5")
    print(f"\nExporting full model to {output_path}...")
    try:
        model.save(output_path, save_format="h5")
        print("✓ Model exported successfully!")
        print(f"\nYou can now use this model in Streamlit!")
        print(f"Model path: {output_path}")
    except Exception as e:
        print(f"Warning: Could not save full model ({e})")
        print("Trying alternative save method...")
        # Try saving as SavedModel format
        output_path_alt = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_manual_best_full")
        model.save(output_path_alt)
        print(f"✓ Model saved as SavedModel format: {output_path_alt}")


if __name__ == "__main__":
    train_and_export(epochs=5)
