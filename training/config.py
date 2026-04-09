"""
config.py
---------
Central configuration for the NeuroVision project.
"""

from __future__ import annotations

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
DATASET_RAW_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw")
DATASET_SPLITS_DIR = os.path.join(PROJECT_ROOT, "dataset", "splits")

TRAIN_DIR = os.path.join(DATASET_SPLITS_DIR, "train")
VAL_DIR = os.path.join(DATASET_SPLITS_DIR, "val")
TEST_DIR = os.path.join(DATASET_SPLITS_DIR, "test")

SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# Class configuration
# Order of classes in the directory structure and label encoding
CLASS_NAMES = ("glaucoma", "normal")
NUM_CLASSES = len(CLASS_NAMES)

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 40
INITIAL_LR = 1e-4
PATIENCE_EARLY_STOP = 8
PATIENCE_LR_REDUCE = 4
LR_REDUCE_FACTOR = 0.5
MIN_LR = 1e-6

RANDOM_SEED = 42

