"""
split_dataset.py
----------------
Create train/validation/test splits (70/15/15) from the raw dataset.

Expected raw structure:
dataset/
  raw/
    glaucoma/
    normal/

Output:
dataset/
  splits/
    train/
      glaucoma/
      normal/
    val/
      glaucoma/
      normal/
    test/
      glaucoma/
      normal/
"""

from __future__ import annotations

import os
import random
import shutil
from typing import List

from training.config import (
    DATASET_RAW_DIR,
    DATASET_SPLITS_DIR,
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CLASS_NAMES,
    RANDOM_SEED,
)


def _prepare_dirs():
    for split_dir in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        for cls in CLASS_NAMES:
            target = os.path.join(split_dir, cls)
            os.makedirs(target, exist_ok=True)


def _split_indices(n: int, train_ratio: float = 0.7, val_ratio: float = 0.15):
    indices = list(range(n))
    random.shuffle(indices)
    train_end = int(train_ratio * n)
    val_end = train_end + int(val_ratio * n)
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return train_idx, val_idx, test_idx


def split_dataset() -> None:
    random.seed(RANDOM_SEED)

    _prepare_dirs()

    total_images = 0
    for cls in CLASS_NAMES:
        src_dir = os.path.join(DATASET_RAW_DIR, cls)
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(
                f"Expected directory {src_dir} for class '{cls}' not found."
            )

        files: List[str] = [
            f
            for f in os.listdir(src_dir)
            if os.path.isfile(os.path.join(src_dir, f))
            and f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        ]
        files.sort()

        n = len(files)
        total_images += n
        if n == 0:
            raise RuntimeError(
                f"No images found for class '{cls}' in {src_dir}. "
                "Please add dataset images to dataset/raw/{glaucoma,normal} before splitting."
            )
        train_idx, val_idx, test_idx = _split_indices(n)

        def _copy(indices, split_root):
            dst_cls_dir = os.path.join(split_root, cls)
            for i in indices:
                src_path = os.path.join(src_dir, files[i])
                dst_path = os.path.join(dst_cls_dir, files[i])
                shutil.copy2(src_path, dst_path)

        _copy(train_idx, TRAIN_DIR)
        _copy(val_idx, VAL_DIR)
        _copy(test_idx, TEST_DIR)

    if total_images == 0:
        raise RuntimeError(
            "No images found in dataset/raw. Please place fundus images under:\n"
            "- dataset/raw/glaucoma/\n"
            "- dataset/raw/normal/\n"
            "then re-run: python -m training.split_dataset"
        )

    print("Dataset split completed.")
    print(f"Train dir: {TRAIN_DIR}")
    print(f"Val dir:   {VAL_DIR}")
    print(f"Test dir:  {TEST_DIR}")


if __name__ == "__main__":
    split_dataset()

