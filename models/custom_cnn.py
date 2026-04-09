"""
custom_cnn.py
--------------
Custom CNN architecture for comparison with transfer learning models.

Designed for 224x224 RGB fundus images with:
- Convolutional blocks
- Batch normalization
- MaxPooling
- Dropout
- Fully connected layers with softmax output
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics

from preprocessing.preprocessing_utils import get_image_size, build_augmentation_layer


def build_custom_cnn(
    num_classes: int = 2, learning_rate: float = 1e-4
) -> tf.keras.Model:
    """
    Build a moderately deep custom CNN.
    """
    img_height, img_width = get_image_size()

    inputs = tf.keras.Input(shape=(img_height, img_width, 3))

    # Data augmentation
    x = build_augmentation_layer()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)

    # Classifier
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="custom_cnn")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.CategoricalCrossentropy(),
        metrics=[
            metrics.CategoricalAccuracy(name="accuracy"),
            metrics.AUC(name="auc", curve="ROC"),
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
        ],
    )

    return model

