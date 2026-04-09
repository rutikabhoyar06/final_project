from __future__ import annotations

"""
Utility to export a full EfficientNetB0 model (.h5) from manually trained
weights produced by `manual_train_efficientnet.py`.

Usage:
    python -m training.export_manual_efficientnet_model
"""

import os
import tensorflow as tf

from models import build_efficientnetb0_model
from training.config import SAVED_MODELS_DIR


def export_model() -> str:
    weights_path = os.path.join(
        SAVED_MODELS_DIR, "efficientnetb0_manual_best.weights.h5"
    )
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}. "
            "Run `python -m training.manual_train_efficientnet` first."
        )

    print("Building EfficientNetB0 architecture...")
    model = build_efficientnetb0_model(learning_rate=1e-4)

    print(f"Loading weights from {weights_path} ...")
    model.load_weights(weights_path)

    output_path = os.path.join(
        SAVED_MODELS_DIR, "efficientnetb0_manual_best_full.h5"
    )
    print(f"Saving full model to {output_path} ...")
    model.save(output_path, save_format="h5")
    print("Model saved successfully.")

    return output_path


if __name__ == "__main__":
    export_model()

