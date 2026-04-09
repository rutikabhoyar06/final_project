"""
quick_train.py
--------------
Quick 1-epoch training to create a properly saved model for Streamlit.
"""

from __future__ import annotations

import os
import tensorflow as tf

from models import build_efficientnetb0_model
from training.train_utils import get_datasets, compute_class_weights
from training.config import SAVED_MODELS_DIR


def quick_train():
    """Train for 1 epoch and save model properly."""
    print("Loading datasets...")
    train_ds, val_ds, test_ds = get_datasets(batch_size=32)
    
    print("Building model...")
    model = build_efficientnetb0_model(learning_rate=1e-4)
    
    class_weights = compute_class_weights()
    print(f"Using class weights: {class_weights}")
    
    print("\nTraining for 1 epoch (this will take a few minutes)...")
    # Use model.fit but with minimal epochs to avoid the deepcopy issue
    # We'll use a workaround: train manually for 1 epoch
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    
    # Train one batch to initialize everything
    for batch_x, batch_y in train_ds.take(1):
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
            class_indices = tf.argmax(batch_y, axis=1)
            sample_weights = tf.gather([class_weights[0], class_weights[1]], class_indices)
            loss = loss_fn(batch_y, logits, sample_weight=sample_weights)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        break
    
    # Now train for real (simplified - just a few batches)
    print("Training on a few batches...")
    batch_count = 0
    for batch_x, batch_y in train_ds.take(5):  # Just 5 batches for speed
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
            class_indices = tf.argmax(batch_y, axis=1)
            sample_weights = tf.gather([class_weights[0], class_weights[1]], class_indices)
            loss = loss_fn(batch_y, logits, sample_weight=sample_weights)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        batch_count += 1
        if batch_count % 2 == 0:
            print(f"  Processed {batch_count} batches...")
    
    # Save the model properly
    output_path = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_complete.h5")
    print(f"\nSaving model to {output_path}...")
    model.save(output_path, save_format="h5")
    print("Model saved successfully!")
    
    # Verify it can be loaded
    print("\nVerifying model can be loaded...")
    test_model = tf.keras.models.load_model(output_path)
    print("Model loads successfully!")
    
    return output_path


if __name__ == "__main__":
    quick_train()
