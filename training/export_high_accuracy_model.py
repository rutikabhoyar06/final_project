"""Load best high-accuracy weights and save a full .h5 model for Streamlit."""

from __future__ import annotations

import json
import os

import tensorflow as tf

from models import build_densenet121_transfer_model
from training.config import SAVED_MODELS_DIR

WEIGHTS = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_best.weights.h5")
OUT = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_full.h5")
MODEL_BUILD_CONFIG = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_model_config.json")


def _load_build_kwargs() -> dict:
    """Match architecture to training run (aug, dropout, L2)."""
    defaults = {
        "learning_rate": 1e-5,
        "train_base": True,
        "augmentation_mode": "balanced",
        "strong_augmentation": False,
        "head_dropout1": 0.48,
        "head_dropout2": 0.38,
        "dense_l2": 1.5e-4,
        "use_focal_loss": True,
        "label_smoothing": 0.0,
        "dense_units": 256,
    }
    if not os.path.isfile(MODEL_BUILD_CONFIG):
        return defaults
    with open(MODEL_BUILD_CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    defaults.update(cfg)
    return defaults


def main() -> None:
    if not os.path.isfile(WEIGHTS):
        raise FileNotFoundError(
            f"Missing {WEIGHTS}. Run: python -m training.train_high_accuracy"
        )
    kw = _load_build_kwargs()
    lr = kw.pop("learning_rate", 1e-5)
    train_base = kw.pop("train_base", True)
    model = build_densenet121_transfer_model(
        learning_rate=lr, train_base=train_base, **kw
    )
    model.load_weights(WEIGHTS)
    print(f"Saving full model to {OUT} ...")
    try:
        model.save(OUT, save_format="h5")
        print("Done.")
    except Exception as e:
        print(f"H5 save failed ({e}); saving Keras format...")
        model.save(OUT.replace(".h5", ".keras"))


if __name__ == "__main__":
    main()
