"""
custom_dataset_loader.py
------------------------
Custom dataset loader that avoids Windows multiprocessing issues.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from preprocessing.preprocessing_utils import get_image_size


def load_image(path: str, target_size: Tuple[int, int]) -> np.ndarray:
    """Load and preprocess a single image."""
    img = Image.open(path).convert("RGB")
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
    return img_array


def create_dataset_from_directory(
    data_dir: str,
    batch_size: int = 32,
    shuffle: bool = True,
    class_names: Tuple[str, str] = ("glaucoma", "normal"),
) -> tf.data.Dataset:
    """
    Create a tf.data.Dataset from directory structure without using multiprocessing.
    
    Expected structure:
    data_dir/
      glaucoma/
        *.png
      normal/
        *.png
    """
    img_height, img_width = get_image_size()
    target_size = (img_height, img_width)
    
    # Collect all image paths and labels
    image_paths = []
    labels = []
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                image_paths.append(os.path.join(class_dir, filename))
                # Create one-hot encoded label
                label = np.zeros(len(class_names), dtype=np.float32)
                label[class_idx] = 1.0
                labels.append(label)
    
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {data_dir}")
    
    # Convert to numpy arrays
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    # Shuffle if requested
    if shuffle:
        indices = np.random.permutation(len(image_paths))
        image_paths = image_paths[indices]
        labels = labels[indices]
    
    # Create dataset from tensor slices
    def load_and_preprocess(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, target_size)
        img = tf.cast(img, tf.float32) / 255.0
        return img, label
    
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
