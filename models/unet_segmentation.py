from __future__ import annotations

"""
U-Net model definition for optic disc / optic cup segmentation.

This module defines a standard 2D U-Net that predicts a 2-channel mask:
channel 0 = optic disc, channel 1 = optic cup.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from preprocessing.preprocessing_utils import get_image_size


def _conv_block(x: tf.Tensor, filters: int) -> tf.Tensor:
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def _encoder_block(x: tf.Tensor, filters: int):
    c = _conv_block(x, filters)
    p = layers.MaxPooling2D((2, 2))(c)
    return c, p


def _decoder_block(x: tf.Tensor, skip: tf.Tensor, filters: int) -> tf.Tensor:
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Concatenate()([x, skip])
    x = _conv_block(x, filters)
    return x


def build_unet(num_classes: int = 2) -> tf.keras.Model:
    """
    Build a U-Net for segmentation.

    Output activation is sigmoid so each channel is treated as an independent
    binary mask (disc, cup).
    """
    img_height, img_width = get_image_size()
    inputs = layers.Input(shape=(img_height, img_width, 3))

    c1, p1 = _encoder_block(inputs, 32)
    c2, p2 = _encoder_block(p1, 64)
    c3, p3 = _encoder_block(p2, 128)
    c4, p4 = _encoder_block(p3, 256)

    bn = _conv_block(p4, 512)

    d4 = _decoder_block(bn, c4, 256)
    d3 = _decoder_block(d4, c3, 128)
    d2 = _decoder_block(d3, c2, 64)
    d1 = _decoder_block(d2, c1, 32)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid")(d1)

    model = models.Model(inputs, outputs, name="unet_disc_cup")
    return model


def dice_coef(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1e-6) -> tf.Tensor:
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return 1.0 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

