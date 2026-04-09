"""
inference.py
------------
Utilities for loading a trained NeuroVision model and running inference
on new retinal fundus images.
"""

from __future__ import annotations

import os
from typing import Tuple, Dict

import numpy as np
import tensorflow as tf
from PIL import Image

from training.config import CLASS_NAMES
from preprocessing.preprocessing_utils import get_image_size


def load_model(model_path: str) -> tf.keras.Model:
    """
    Load a trained Keras model from disk.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = tf.keras.models.load_model(model_path)
    return model


def preprocess_image_for_inference(image_path: str) -> np.ndarray:
    """
    Load and preprocess a single image for inference.

    Returns a numpy array of shape (1, H, W, 3) with values in [0, 1].
    """
    img_height, img_width = get_image_size()
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_height, img_width))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(
    model: tf.keras.Model, image_path: str
) -> Tuple[str, float, Dict[str, float]]:
    """
    Predict class for a single image.

    Returns
    -------
    predicted_label : str
        Human-readable label ("Glaucoma Detected" | "Normal Eye").
    confidence : float
        Confidence score (probability) for the predicted class.
    class_probabilities : dict
        Mapping from class name to probability.
    """
    x = preprocess_image_for_inference(image_path)
    probs = model.predict(x, verbose=0)[0]

    # By convention CLASS_NAMES = ("glaucoma", "normal")
    # Softmax output -> probs[0] = P(glaucoma), probs[1] = P(normal)
    p_glaucoma = float(probs[0])
    p_normal = float(probs[1])

    class_probs = {
        "glaucoma": p_glaucoma,
        "normal": p_normal,
    }

    # Always predict one class: use argmax to choose the class with highest probability
    pred_idx = int(np.argmax(probs))
    if pred_idx == 0:  # glaucoma
        label = "Glaucoma Detected"
        confidence = p_glaucoma
    else:  # normal
        label = "Normal Eye"
        confidence = p_normal

    return label, confidence, class_probs


if __name__ == "__main__":
    # Simple CLI example
    import argparse

    parser = argparse.ArgumentParser(description="Run inference on a retinal image.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .h5 model.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to fundus image.")
    args = parser.parse_args()

    model = load_model(args.model_path)
    label, conf, class_probs = predict_image(model, args.image_path)

    print(f"Prediction: {label} (confidence: {conf:.4f})")
    print("Class probabilities:", class_probs)

