"""
train_models_sequential.py
-------------------------
Train models one by one with progress updates and save results.
"""

import os
import sys
import json
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '1'

import tensorflow as tf
from models import (
    build_efficientnetb0_model,
    build_resnet50_model,
    build_vgg16_model,
    build_densenet121_model,
    build_custom_cnn,
)
from training.config import SAVED_MODELS_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, CLASS_NAMES
from preprocessing.custom_dataset_loader import create_dataset_from_directory
from training.train_utils import compute_class_weights


def train_one_epoch(model, train_ds, optimizer, loss_fn, class_weight):
    """Train for one epoch."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in train_ds:
        batch_size = tf.shape(batch_y)[0]
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
            class_indices = tf.argmax(batch_y, axis=1)
            sample_weights = tf.gather([class_weight[0], class_weight[1]], class_indices)
            loss = loss_fn(batch_y, logits, sample_weight=sample_weights)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        preds = tf.argmax(logits, axis=1)
        correct = tf.reduce_sum(tf.cast(tf.equal(preds, class_indices), dtype=tf.int32))

        total_loss += float(loss) * int(batch_size)
        total_correct += int(correct)
        total_samples += int(batch_size)

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def evaluate(model, ds):
    """Evaluate model."""
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in ds:
        logits = model(batch_x, training=False)
        loss = loss_fn(batch_y, logits)
        preds = tf.argmax(logits, axis=1)
        class_indices = tf.argmax(batch_y, axis=1)
        correct = tf.reduce_sum(tf.cast(tf.equal(preds, class_indices), dtype=tf.int32))
        batch_size = tf.shape(batch_y)[0]
        total_loss += float(loss) * int(batch_size)
        total_correct += int(correct)
        total_samples += int(batch_size)

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def train_single_model(model_name, build_fn, epochs=10):
    """Train a single model."""
    print(f"\n{'='*80}")
    print(f"Training {model_name}")
    print(f"{'='*80}")
    
    print("Loading datasets...")
    train_ds = create_dataset_from_directory(TRAIN_DIR, batch_size=32, shuffle=True, class_names=CLASS_NAMES)
    val_ds = create_dataset_from_directory(VAL_DIR, batch_size=32, shuffle=False, class_names=CLASS_NAMES)
    test_ds = create_dataset_from_directory(TEST_DIR, batch_size=32, shuffle=False, class_names=CLASS_NAMES)
    print("Datasets loaded!")
    
    print("Building model...")
    model = build_fn(learning_rate=1e-4)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    class_weights = compute_class_weights()
    print(f"Class weights: {class_weights}")
    
    best_val_loss = float("inf")
    best_val_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_ds, optimizer, loss_fn, class_weights)
        val_loss, val_acc = evaluate(model, val_ds)
        
        print(f"Epoch {epoch}/{epochs} - Train: loss={train_loss:.4f}, acc={train_acc:.4f} | Val: loss={val_loss:.4f}, acc={val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
    
    test_loss, test_acc = evaluate(model, test_ds)
    print(f"\n{model_name} Results:")
    print(f"  Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test Loss: {test_loss:.4f}")
    
    # Save model weights
    weights_path = os.path.join(SAVED_MODELS_DIR, f"{model_name.lower()}_weights.h5")
    model.save_weights(weights_path)
    print(f"Model weights saved to: {weights_path}")
    
    return {
        "model_name": model_name,
        "val_acc": float(best_val_acc),
        "test_acc": float(test_acc),
        "test_loss": float(test_loss),
    }


def main():
    """Train all models sequentially."""
    models = [
        ("EfficientNetB0", build_efficientnetb0_model),
        ("ResNet50", build_resnet50_model),
        ("VGG16", build_vgg16_model),
        ("DenseNet121", build_densenet121_model),
        ("CustomCNN", build_custom_cnn),
    ]
    
    results = []
    epochs = 10  # Start with 10 epochs for faster results
    
    for model_name, build_fn in models:
        try:
            result = train_single_model(model_name, build_fn, epochs=epochs)
            results.append(result)
        except Exception as e:
            print(f"\nERROR training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "model_name": model_name,
                "val_acc": 0.0,
                "test_acc": 0.0,
                "test_loss": float('inf'),
                "error": str(e),
            })
    
    # Print summary
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Val Acc':<15} {'Test Acc':<15} {'Test Loss':<15}")
    print("-"*80)
    for r in results:
        if "error" in r:
            print(f"{r['model_name']:<20} {'ERROR':<15} {'ERROR':<15} {'ERROR':<15}")
        else:
            print(f"{r['model_name']:<20} {r['val_acc']*100:>6.2f}%        {r['test_acc']*100:>6.2f}%        {r['test_loss']:>10.4f}")
    print("="*80)
    
    # Save results to JSON
    results_path = os.path.join(SAVED_MODELS_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    # Find best model
    valid_results = [r for r in results if "error" not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['test_acc'])
        print(f"\n🏆 Best Model: {best['model_name']} with Test Accuracy: {best['test_acc']*100:.2f}%")
    
    return results


if __name__ == "__main__":
    main()
