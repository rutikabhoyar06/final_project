"""
fix_saved_model.py
------------------
Rebuild and save a complete EfficientNetB0 model that can be loaded properly.
"""

from __future__ import annotations

import os
import tensorflow as tf

from models import build_efficientnetb0_model
from training.config import SAVED_MODELS_DIR


def fix_model():
    """Rebuild model architecture and save it properly."""
    print("Building EfficientNetB0 model architecture...")
    model = build_efficientnetb0_model(learning_rate=1e-4)
    
    # Create a fresh model (weights will be randomly initialized)
    print("Creating fresh model structure...")
    
    # Save as complete model
    output_path = os.path.join(SAVED_MODELS_DIR, "efficientnetb0_complete.h5")
    print(f"\nSaving complete model to {output_path}...")
    model.save(output_path, save_format="h5")
    print("Model saved successfully!")
    
    # Verify it can be loaded
    print("\nVerifying model can be loaded...")
    test_model = tf.keras.models.load_model(output_path)
    print("Model loads successfully!")
    print(f"\nModel summary:")
    test_model.summary()
    
    return output_path


if __name__ == "__main__":
    fix_model()
