"""
base_models.py
--------------
Transfer-learning-based architectures for NeuroVision.

Implements:
- ResNet50
- EfficientNetB0
- VGG16

Each function returns a compiled Keras model ready for training.
"""

from __future__ import annotations

from typing import Literal, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, applications, optimizers, losses, metrics, regularizers

from preprocessing.preprocessing_utils import (
    get_image_size,
    build_augmentation_layer,
    build_augmentation_layer_balanced,
    build_augmentation_layer_strong,
)


def _build_classification_head(
    base_model: tf.keras.Model,
    num_classes: int = 2,
    dropout_rate: float = 0.5,
    train_base: bool = False,
) -> tf.keras.Model:
    """
    Attach a custom classification head to a pretrained backbone.
    """
    img_height, img_width = get_image_size()
    inputs = tf.keras.Input(shape=(img_height, img_width, 3))

    # Data augmentation only during training
    x = build_augmentation_layer()(inputs)

    # Preprocessing layer
    # For simplicity and robustness across Keras versions, we avoid
    # backbone-specific preprocessing functions and instead rely on
    # simple [0, 1] normalization from the preprocessing pipeline.
    # If you want to use model-specific preprocessing, you can add it here.

    base_model.trainable = train_base
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate / 2.0)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"{base_model.name}_head")
    return model


def _compile_model(model: tf.keras.Model, learning_rate: float = 1e-4) -> tf.keras.Model:
    """
    Compile the model with standard configuration for this project.

    Note:
    -----
    We use only string-based metrics (e.g. "accuracy") instead of metric
    objects to avoid pickling/deepcopy issues with some Keras versions
    in certain environments.
    """
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def build_resnet50_model(
    num_classes: int = 2, learning_rate: float = 1e-4, train_base: bool = False
) -> tf.keras.Model:
    """
    Build a ResNet50-based classifier.

    Parameters
    ----------
    num_classes : int
        Number of output classes (2 for {glaucoma, normal}).
    learning_rate : float
        Initial learning rate for Adam.
    train_base : bool
        Whether to fine-tune the backbone during initial training.
    """
    img_height, img_width = get_image_size()
    base_model = applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(img_height, img_width, 3),
    )
    model = _build_classification_head(
        base_model, num_classes=num_classes, dropout_rate=0.5, train_base=train_base
    )
    return _compile_model(model, learning_rate)


def build_efficientnetb0_model(
    num_classes: int = 2, learning_rate: float = 1e-4, train_base: bool = False
) -> tf.keras.Model:
    """
    Build an EfficientNetB0-based classifier.

    Note: On some Keras/TensorFlow versions, loading ImageNet weights for
    EfficientNetB0 together with custom input shapes can lead to channel
    mismatch errors. To ensure robust training in this project setup,
    we initialize EfficientNetB0 **without** pretrained weights
    (weights=None) and train it end-to-end on the fundus dataset.
    """
    img_height, img_width = get_image_size()
    base_model = applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(img_height, img_width, 3),
    )
    model = _build_classification_head(
        base_model, num_classes=num_classes, dropout_rate=0.4, train_base=train_base
    )
    return _compile_model(model, learning_rate)


def build_vgg16_model(
    num_classes: int = 2, learning_rate: float = 1e-4, train_base: bool = False
) -> tf.keras.Model:
    """
    Build a VGG16-based classifier.

    VGG16 is deeper and less parameter efficient than modern networks like
    EfficientNet, but is included as a strong baseline and for comparison.
    """
    img_height, img_width = get_image_size()
    base_model = applications.VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(img_height, img_width, 3),
    )
    model = _build_classification_head(
        base_model, num_classes=num_classes, dropout_rate=0.5, train_base=train_base
    )
    return _compile_model(model, learning_rate)


def build_densenet121_transfer_model(
    num_classes: int = 2,
    learning_rate: float = 1e-4,
    train_base: bool = False,
    label_smoothing: float = 0.05,
    strong_augmentation: bool = True,
    augmentation_mode: Literal["strong", "balanced", "standard"] | None = None,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    head_dropout1: float = 0.45,
    head_dropout2: float = 0.35,
    dense_units: int = 256,
    dense_l2: float = 1e-4,
) -> tf.keras.Model:
    """
    DenseNet121 with ImageNet weights + correct ``preprocess_input`` for transfer learning.

    Input images are expected in [0, 1] (same as the rest of the pipeline). Use this
    model for high-accuracy training; inference must use the saved full model so
    preprocessing matches.

    Parameters
    ----------
    augmentation_mode
        If set, overrides ``strong_augmentation``: ``"strong"``, ``"balanced"``, or
        ``"standard"``. Balanced is recommended when reducing over-augmentation.
    head_dropout1, head_dropout2
        Dropout after pooling / after first dense (reduce overfitting).
    dense_l2
        L2 kernel regularizer on the dense classifier layers.
    """
    img_height, img_width = get_image_size()
    inputs = tf.keras.Input(shape=(img_height, img_width, 3))

    if augmentation_mode == "strong":
        aug = build_augmentation_layer_strong()
    elif augmentation_mode == "balanced":
        aug = build_augmentation_layer_balanced()
    elif augmentation_mode == "standard":
        aug = build_augmentation_layer()
    elif strong_augmentation:
        aug = build_augmentation_layer_strong()
    else:
        aug = build_augmentation_layer()
    x = aug(inputs)
    x = layers.Lambda(
        lambda img: applications.densenet.preprocess_input(img * 255.0),
        name="densenet_preprocess",
    )(x)

    base_model = applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=(img_height, img_width, 3),
        name="densenet121_backbone",
    )
    base_model.trainable = train_base
    x = base_model(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(head_dropout1)(x)
    reg = regularizers.l2(dense_l2) if dense_l2 and dense_l2 > 0 else None
    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=reg,
        bias_regularizer=reg,
    )(x)
    x = layers.Dropout(head_dropout2)(x)
    # float32 logits for numerical stability with mixed_float16 policy
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="probs",
    )(x)

    model = models.Model(inputs, outputs, name="densenet121_transfer_head")

    if use_focal_loss:
        try:
            focal = losses.CategoricalFocalCrossentropy(
                alpha=focal_alpha, gamma=focal_gamma
            )
        except (AttributeError, TypeError):
            focal = losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        loss_fn = focal
    else:
        loss_fn = losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    # AdamW often generalizes better than Adam for fine-tuning
    try:
        opt = optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4)
    except Exception:
        opt = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])
    return model


def build_densenet121_model(
    num_classes: int = 2, learning_rate: float = 1e-4, train_base: bool = False
) -> tf.keras.Model:
    """
    Build a DenseNet121-based classifier.

    DenseNet121 uses dense connections between layers, making it efficient
    and effective for medical image classification tasks.
    """
    img_height, img_width = get_image_size()
    base_model = applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=(img_height, img_width, 3),
    )
    model = _build_classification_head(
        base_model, num_classes=num_classes, dropout_rate=0.5, train_base=train_base
    )
    return _compile_model(model, learning_rate)

