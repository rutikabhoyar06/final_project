"""
train_utils.py
--------------
Common training utilities for NeuroVision:
- Dataset loading for train/val/test
- Callback construction (early stopping, LR scheduling, checkpoints)
"""

from __future__ import annotations

import os
from typing import Tuple, Dict

import tensorflow as tf
from tensorflow.keras import callbacks

from training.config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CLASS_NAMES,
    BATCH_SIZE,
    EPOCHS,
    INITIAL_LR,
    PATIENCE_EARLY_STOP,
    PATIENCE_LR_REDUCE,
    LR_REDUCE_FACTOR,
    MIN_LR,
    SAVED_MODELS_DIR,
)
from preprocessing.preprocessing_utils import (
    create_image_dataset_from_directory,
    count_images_in_directory,
    get_class_weights_from_counts,
)


def get_datasets(
    batch_size: int | None = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Create tf.data Datasets for train, validation, and test splits.
    """
    if batch_size is None:
        batch_size = BATCH_SIZE

    train_ds = create_image_dataset_from_directory(
        TRAIN_DIR,
        batch_size=batch_size,
        validation_split=None,
        subset=None,
        class_names=CLASS_NAMES,
        shuffle=True,
    )
    val_ds = create_image_dataset_from_directory(
        VAL_DIR,
        batch_size=batch_size,
        validation_split=None,
        subset=None,
        class_names=CLASS_NAMES,
        shuffle=False,
    )
    test_ds = create_image_dataset_from_directory(
        TEST_DIR,
        batch_size=batch_size,
        validation_split=None,
        subset=None,
        class_names=CLASS_NAMES,
        shuffle=False,
    )
    return train_ds, val_ds, test_ds


def build_callbacks(model_name: str) -> list[callbacks.Callback]:
    """
    Build standard callbacks:
    - EarlyStopping (on val_loss)
    - ReduceLROnPlateau
    - ModelCheckpoint
    """
    checkpoint_path = os.path.join(
        SAVED_MODELS_DIR, f"{model_name}_best_val_loss.h5"
    )

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE_EARLY_STOP,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=LR_REDUCE_FACTOR,
        patience=PATIENCE_LR_REDUCE,
        min_lr=MIN_LR,
        verbose=1,
    )

    checkpoint = callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    return [early_stop, reduce_lr, checkpoint]


def compute_class_weights() -> Dict[int, float]:
    """
    Compute class weights based on training set distribution.
    """
    num_glaucoma, num_normal = count_images_in_directory(TRAIN_DIR)
    return get_class_weights_from_counts(num_glaucoma, num_normal)


def print_split_statistics() -> None:
    """Print image counts per class for train / val / test (check stratification)."""
    for name, root in (
        ("train", TRAIN_DIR),
        ("val", VAL_DIR),
        ("test", TEST_DIR),
    ):
        ng, nn = count_images_in_directory(root)
        tot = ng + nn
        pct_g = 100.0 * ng / tot if tot else 0.0
        print(
            f"  [{name}] glaucoma={ng}, normal={nn}, total={tot}  ({pct_g:.1f}% glaucoma)"
        )


def get_oversampled_train_dataset(batch_size: int) -> tf.data.Dataset:
    """
    Oversample the minority class so both classes contribute **equal** sample counts
    per epoch (before batching). Use together with ``class_weight`` in ``fit`` for
    severe imbalance, or alone for moderate imbalance.

    Raises if either class folder is empty.
    """
    import numpy as np

    from preprocessing.preprocessing_utils import get_image_size

    img_h, img_w = get_image_size()
    paths_g: list[str] = []
    paths_n: list[str] = []
    for f in os.listdir(os.path.join(TRAIN_DIR, CLASS_NAMES[0])):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            paths_g.append(os.path.join(TRAIN_DIR, CLASS_NAMES[0], f))
    for f in os.listdir(os.path.join(TRAIN_DIR, CLASS_NAMES[1])):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            paths_n.append(os.path.join(TRAIN_DIR, CLASS_NAMES[1], f))

    if not paths_g or not paths_n:
        raise RuntimeError(
            "Balanced training requires non-empty glaucoma and normal folders under TRAIN_DIR."
        )

    n_g, n_n = len(paths_g), len(paths_n)
    target = max(n_g, n_n)
    if n_g < target:
        reps = int(np.ceil(target / n_g))
        paths_g = (paths_g * reps)[:target]
    if n_n < target:
        reps = int(np.ceil(target / n_n))
        paths_n = (paths_n * reps)[:target]

    paths = paths_g + paths_n
    labels = [0] * len(paths_g) + [1] * len(paths_n)
    combined = list(zip(paths, labels))
    rng = np.random.default_rng(42)
    rng.shuffle(combined)
    paths, labels = zip(*combined)
    paths, labels = list(paths), list(labels)

    y_onehot = np.eye(len(CLASS_NAMES), dtype=np.float32)[labels]

    ds = tf.data.Dataset.from_tensor_slices((paths, y_onehot))

    def _load(path, y):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_h, img_w])
        img = tf.cast(img, tf.float32) / 255.0
        return img, y

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(min(4096, len(paths)))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

