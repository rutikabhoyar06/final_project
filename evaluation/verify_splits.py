"""
Verify train/val/test splits: class counts and balance.

A stratified split (same class ratio in each split) helps reliable validation.
Run after ``python -m training.split_dataset``:

    python -m evaluation.verify_splits

If one split is very skewed vs another, re-run splitting with a fixed seed or
collect more data for the minority class.
"""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.train_utils import print_split_statistics
from training.config import TRAIN_DIR, VAL_DIR, TEST_DIR


def main() -> None:
    print("Dataset split statistics (NeuroVision)\n")
    print(f"TRAIN_DIR: {TRAIN_DIR}")
    print(f"VAL_DIR:   {VAL_DIR}")
    print(f"TEST_DIR:  {TEST_DIR}\n")
    print_split_statistics()
    print(
        "\nTip: train/val/test should have similar glaucoma % if split_dataset "
        "used random shuffling per class."
    )


if __name__ == "__main__":
    main()
