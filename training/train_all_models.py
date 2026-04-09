"""
train_all_models.py
-------------------
Train all configured models sequentially:
- ResNet50
- EfficientNetB0
- VGG16
- Custom CNN

This script is useful for systematic comparison in experiments.
"""

from __future__ import annotations

from training.train_single_model import train
from training.config import EPOCHS, INITIAL_LR


def main():
    model_names = ["resnet50", "efficientnetb0", "vgg16", "custom"]
    for name in model_names:
        print("=" * 80)
        print(f"Training model: {name}")
        print("=" * 80)
        train(name, epochs=EPOCHS, learning_rate=INITIAL_LR)


if __name__ == "__main__":
    main()

