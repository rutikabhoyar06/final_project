from __future__ import annotations

"""
Train a U-Net model for optic disc / cup segmentation.

Expected dataset structure:

    dataset/
      segmentation/
        images/
          *.png / *.jpg
        disc_masks/
          *.png  (binary disc mask, 0/255)
        cup_masks/
          *.png  (binary cup mask, 0/255)

All three folders must contain files with matching filenames (e.g., "img001.png").

Usage:
    python -m training.train_unet_segmentation --epochs 40
"""

import argparse
import os
from typing import Tuple

import numpy as np
import tensorflow as tf

from models.unet_segmentation import build_unet, bce_dice_loss, dice_coef
from preprocessing.preprocessing_utils import get_image_size
from training.config import PROJECT_ROOT


SEG_ROOT = os.path.join(PROJECT_ROOT, "dataset", "segmentation")
IMAGES_DIR = os.path.join(SEG_ROOT, "images")
DISC_DIR = os.path.join(SEG_ROOT, "disc_masks")
CUP_DIR = os.path.join(SEG_ROOT, "cup_masks")


def _load_paths() -> Tuple[list[str], list[str], list[str]]:
    filenames = [
        f
        for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    ]
    filenames.sort()

    img_paths = [os.path.join(IMAGES_DIR, f) for f in filenames]
    disc_paths = [os.path.join(DISC_DIR, f) for f in filenames]
    cup_paths = [os.path.join(CUP_DIR, f) for f in filenames]

    return img_paths, disc_paths, cup_paths


def _load_image(path: tf.Tensor, img_height: int, img_width: int) -> tf.Tensor:
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, (img_height, img_width))
    img = tf.cast(img, tf.float32) / 255.0
    return img


def _load_mask(path: tf.Tensor, img_height: int, img_width: int) -> tf.Tensor:
    img_bytes = tf.io.read_file(path)
    mask = tf.image.decode_image(img_bytes, channels=1, expand_animations=False)
    mask = tf.image.resize(mask, (img_height, img_width), method="nearest")
    mask = tf.cast(mask > 127, tf.float32)  # binary
    return mask


def _make_dataset(batch_size: int = 4) -> tf.data.Dataset:
    img_h, img_w = get_image_size()
    img_paths, disc_paths, cup_paths = _load_paths()

    ds = tf.data.Dataset.from_tensor_slices((img_paths, disc_paths, cup_paths))

    def _map_fn(ip, dp, cp):
        img = _load_image(ip, img_h, img_w)
        disc = _load_mask(dp, img_h, img_w)
        cup = _load_mask(cp, img_h, img_w)
        mask = tf.concat([disc, cup], axis=-1)  # H x W x 2
        return img, mask

    ds = ds.shuffle(buffer_size=len(img_paths))
    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def train_unet(epochs: int = 40, batch_size: int = 4) -> None:
    if not (os.path.isdir(IMAGES_DIR) and os.path.isdir(DISC_DIR) and os.path.isdir(CUP_DIR)):
        raise FileNotFoundError(
            f"Expected segmentation folders under {SEG_ROOT}:\n"
            f"  - images/\n  - disc_masks/\n  - cup_masks/\n"
        )

    print("Preparing segmentation dataset...")
    ds = _make_dataset(batch_size=batch_size)

    print("Building U-Net model...")
    model = build_unet(num_classes=2)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=bce_dice_loss,
        metrics=[dice_coef],
    )
    model.summary()

    ckpt_path = os.path.join(SEG_ROOT, "unet_best.weights.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
    ]

    # Simple train/val split using take/skip
    ds = ds.shuffle(100, reshuffle_each_iteration=False)
    val_ds = ds.take(1)
    train_ds = ds.skip(1)

    print("Starting U-Net training...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    full_model_path = os.path.join(SEG_ROOT, "unet_disc_cup_full.h5")
    model.save(full_model_path, save_format="h5")
    print(f"U-Net model saved to: {full_model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for disc/cup segmentation.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_unet(epochs=args.epochs, batch_size=args.batch_size)

