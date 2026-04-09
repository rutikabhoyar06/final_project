"""
train_single_model.py
---------------------
Train a single model (ResNet50, EfficientNetB0, VGG16, or Custom CNN)
on the glaucoma vs normal classification task.

Usage:
    python -m training.train_single_model --model resnet50
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Any

import tensorflow as tf

from training.config import (
    EPOCHS,
    INITIAL_LR,
    SAVED_MODELS_DIR,
)
from training.train_utils import (
    get_datasets,
    build_callbacks,
    compute_class_weights,
)
from models import (
    build_resnet50_model,
    build_efficientnetb0_model,
    build_vgg16_model,
    build_custom_cnn,
)


def get_model_by_name(name: str, learning_rate: float) -> tf.keras.Model:
    name = name.lower()
    if name == "resnet50":
        return build_resnet50_model(learning_rate=learning_rate)
    if name in ("efficientnetb0", "efficientnet"):
        return build_efficientnetb0_model(learning_rate=learning_rate)
    if name == "vgg16":
        return build_vgg16_model(learning_rate=learning_rate)
    if name in ("custom", "custom_cnn"):
        return build_custom_cnn(learning_rate=learning_rate)
    raise ValueError(f"Unknown model name: {name}")


def train(model_name: str, epochs: int = EPOCHS, learning_rate: float = INITIAL_LR):
    train_ds, val_ds, test_ds = get_datasets()
    model = get_model_by_name(model_name, learning_rate)

    model.summary()

    callbacks = build_callbacks(model_name)
    class_weights = compute_class_weights()
    print(f"Using class weights: {class_weights}")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # Save final model
    final_model_path = os.path.join(SAVED_MODELS_DIR, f"{model_name}_final.h5")
    model.save(final_model_path)
    print(f"Final model saved to: {final_model_path}")

    # Evaluate on test set
    test_metrics = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", test_metrics)

    # Save history and metrics for later comparison
    history_path = os.path.join(SAVED_MODELS_DIR, f"{model_name}_history.json")
    logs = {k: [float(x) for x in v] for k, v in history.history.items()}

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "history": logs,
                "test_metrics": {k: float(v) for k, v in test_metrics.items()},
            },
            f,
            indent=2,
        )
    print(f"Training history and metrics saved to: {history_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single NeuroVision model.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name: resnet50 | efficientnetb0 | vgg16 | custom",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Number of training epochs (default from config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=INITIAL_LR,
        help="Initial learning rate for Adam.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.model, epochs=args.epochs, learning_rate=args.lr)

