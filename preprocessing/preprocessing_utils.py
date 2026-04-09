"""
preprocessing_utils.py
-----------------------
Utility functions for loading, preprocessing, and augmenting retinal fundus images
for the NeuroVision glaucoma detection project.

All image operations are implemented with TensorFlow/Keras so that the same
preprocessing can be reused consistently during training and inference.
"""

from __future__ import annotations

import os
from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers


def get_image_size() -> Tuple[int, int]:
    """
    Central place to define the target image size.

    Returns
    -------
    (height, width) as a tuple of ints.
    """
    return 224, 224


def build_augmentation_layer() -> tf.keras.Sequential:
    """
    Build a Keras Sequential model that performs data augmentation.

    Augmentations:
    - Random rotation
    - Random horizontal and vertical flips
    - Random zoom
    - Random brightness/contrast (via RandomContrast and RandomBrightness)

    This layer is only applied during training.
    """
    img_height, img_width = get_image_size()

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(0.10, fill_mode="nearest"),
            # Glaucoma cues are not strictly flip-invariant vertically.
            layers.RandomFlip("horizontal"),
            layers.RandomZoom(0.1, 0.1),
            layers.RandomContrast(0.1),
            # Approximate brightness adjustment using small shifts
            layers.RandomBrightness(factor=0.1),
        ],
        name="data_augmentation",
    )
    data_augmentation.build(input_shape=(None, img_height, img_width, 3))
    return data_augmentation


def build_augmentation_layer_strong() -> tf.keras.Sequential:
    """
    Stronger augmentation for retinal fundus images (helps generalization / accuracy).

    Use for high-accuracy transfer-learning training; slightly more aggressive than
    :func:`build_augmentation_layer`.
    """
    img_height, img_width = get_image_size()
    data_augmentation = tf.keras.Sequential(
        [
            # Still "strong", but keep it less destructive to reduce train/val gap.
            layers.RandomRotation(0.14, fill_mode="nearest"),
            layers.RandomFlip("horizontal"),
            layers.RandomZoom((-0.15, 0.15), (-0.15, 0.15)),
            layers.RandomTranslation(0.10, 0.10, fill_mode="nearest"),
            layers.RandomContrast(0.15),
            layers.RandomBrightness(factor=0.15),
        ],
        name="data_augmentation_strong",
    )
    data_augmentation.build(input_shape=(None, img_height, img_width, 3))
    return data_augmentation


def build_augmentation_layer_balanced() -> tf.keras.Sequential:
    """
    **Balanced** fundus augmentation: stronger than :func:`build_augmentation_layer`
    but slightly gentler than :func:`build_augmentation_layer_strong` to reduce
    over-augmentation risk (weaker zoom/translation than ``strong``).

    Good default when validation accuracy plateaus or train/val gap is large.
    """
    img_height, img_width = get_image_size()
    data_augmentation = tf.keras.Sequential(
        [
            # Balanced = gentler than strong to avoid over-augmentation.
            layers.RandomRotation(0.11, fill_mode="nearest"),
            layers.RandomFlip("horizontal"),
            layers.RandomZoom((-0.11, 0.11), (-0.11, 0.11)),
            layers.RandomTranslation(0.06, 0.06, fill_mode="nearest"),
            layers.RandomContrast(0.10),
            layers.RandomBrightness(factor=0.10),
        ],
        name="data_augmentation_balanced",
    )
    data_augmentation.build(input_shape=(None, img_height, img_width, 3))
    return data_augmentation


def decode_img(img_bytes: tf.Tensor) -> tf.Tensor:
    """
    Decode an image from bytes, resize, and normalize it.

    Parameters
    ----------
    img_bytes : tf.Tensor
        Raw image bytes.

    Returns
    -------
    tf.Tensor
        A float32 tensor of shape (H, W, 3) with values in [0, 1].
    """
    img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
    img_height, img_width = get_image_size()
    img = tf.image.resize(img, [img_height, img_width])
    img = tf.cast(img, tf.float32) / 255.0
    return img


def load_and_preprocess_image(path: tf.Tensor) -> tf.Tensor:
    """
    Load an image from disk and apply standard preprocessing (resize + normalize).
    """
    img_bytes = tf.io.read_file(path)
    return decode_img(img_bytes)


def configure_for_performance(
    ds: tf.data.Dataset, batch_size: int, shuffle: bool = True
) -> tf.data.Dataset:
    """
    Apply typical tf.data performance optimizations.
    """
    if shuffle:
        ds = ds.shuffle(buffer_size=1000, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds


def create_image_dataset_from_directory(
    data_dir: str,
    image_size: Tuple[int, int] | None = None,
    batch_size: int = 32,
    validation_split: float | None = None,
    subset: str | None = None,
    seed: int = 42,
    class_names: Tuple[str, str] | None = None,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """
    Thin wrapper around tf.keras.utils.image_dataset_from_directory
    with sensible defaults for this project.

    Used for train/val/test set creation once the dataset/splits
    directory is prepared.
    """
    if image_size is None:
        image_size = get_image_size()

    if class_names is not None:
        # Ensure class names are in a stable, known order
        # e.g. ("glaucoma", "normal") or ("normal", "glaucoma")
        class_names = list(class_names)

    # Disable multiprocessing on Windows to avoid access denied errors
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings
    
    # Note: Some TensorFlow/Keras versions do not support the
    # `num_parallel_calls` argument on image_dataset_from_directory.
    # To keep compatibility, we rely on the default internal settings here.
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=shuffle,
        seed=seed,
        validation_split=validation_split,
        subset=subset,
    )
    # Normalize to [0, 1]
    normalization_layer = layers.Rescaling(1.0 / 255.0)
    ds = ds.map(lambda x, y: (normalization_layer(x), y))
    return ds


def get_class_weights_from_counts(
    num_glaucoma: int, num_normal: int
) -> dict[int, float]:
    """
    Compute class weights to compensate for imbalance.

    Parameters
    ----------
    num_glaucoma : int
        Number of glaucoma images.
    num_normal : int
        Number of normal images.

    Returns
    -------
    dict
        Mapping from class index to weight, suitable for Keras' class_weight argument.
        Class index convention: 0 -> glaucoma, 1 -> normal (configurable in config.py).
    """
    total = num_glaucoma + num_normal
    if total == 0:
        return {0: 1.0, 1: 1.0}

    # Inverse frequency weighting
    weight_glaucoma = total / (2.0 * max(num_glaucoma, 1))
    weight_normal = total / (2.0 * max(num_normal, 1))
    return {0: weight_glaucoma, 1: weight_normal}


def count_images_in_directory(data_dir: str) -> Tuple[int, int]:
    """
    Count glaucoma and normal images in a directory.

    Assumes subdirectories:
    - data_dir/glaucoma
    - data_dir/normal

    Returns
    -------
    (num_glaucoma, num_normal)
    """
    glaucoma_dir = os.path.join(data_dir, "glaucoma")
    normal_dir = os.path.join(data_dir, "normal")

    def _count_files(d: str) -> int:
        if not os.path.isdir(d):
            return 0
        return sum(
            1
            for f in os.listdir(d)
            if os.path.isfile(os.path.join(d, f))
            and f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        )

    return _count_files(glaucoma_dir), _count_files(normal_dir)

