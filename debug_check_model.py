from __future__ import annotations

"""
Small helper script to inspect predictions of the current EfficientNetB0
model used for glaucoma classification.

Usage:
    python debug_check_model.py
"""

import os
import numpy as np
import tensorflow as tf

from training.config import TEST_DIR, SAVED_MODELS_DIR, CLASS_NAMES
from preprocessing.preprocessing_utils import get_image_size


def main() -> None:
    img_h, img_w = get_image_size()
    model_path = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_best_val_loss.h5")
    print("Model path:", model_path)
    print("Exists:", os.path.isfile(model_path))

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded.")

    print("Loading a small test batch...")
    ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=list(CLASS_NAMES),
        color_mode="rgb",
        batch_size=8,
        image_size=(img_h, img_w),
        shuffle=False,
    )
    norm = tf.keras.layers.Rescaling(1.0 / 255.0)

    for batch_x, batch_y in ds.take(1):
        batch_x = norm(batch_x)
        probs = model.predict(batch_x, verbose=0)
        print("probs shape:", probs.shape)
        print("probs:\n", probs)
        print("argmax predictions:", np.argmax(probs, axis=1))
        print("true labels:", np.argmax(batch_y.numpy(), axis=1))
        break


if __name__ == "__main__":
    main()

