"""
Export stratified K-fold file lists for manual or scripted training (optional CV).

Does **not** train models — it only writes which files belong to each fold’s
train vs validation set so you can audit balance or plug into a custom loop.

    python -m evaluation.stratified_kfold --folds 5 --out_dir kfold_lists

Requires scikit-learn.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import StratifiedKFold

from training.config import CLASS_NAMES, TRAIN_DIR, VAL_DIR


def _collect_paths_and_labels() -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for cls_idx, cls in enumerate(CLASS_NAMES):
        for root in (TRAIN_DIR, VAL_DIR):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                    paths.append(os.path.join(d, f))
                    labels.append(cls_idx)
    return paths, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out_dir", type=str, default="kfold_lists")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths, y = _collect_paths_and_labels()
    if len(paths) < args.folds * 2:
        print(
            f"Need at least {args.folds * 2} images for {args.folds}-fold CV; got {len(paths)}."
        )
        sys.exit(1)

    out_root = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_root, exist_ok=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold_dir = os.path.join(out_root, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)
        with open(os.path.join(fold_dir, "train_paths.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(paths[i] for i in train_idx))
        with open(os.path.join(fold_dir, "val_paths.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(paths[i] for i in val_idx))
        ng = sum(1 for i in val_idx if y[i] == 0)
        nn = sum(1 for i in val_idx if y[i] == 1)
        print(f"fold {fold}: val size={len(val_idx)} (glaucoma={ng}, normal={nn})")

    meta = {
        "n_folds": args.folds,
        "n_total": len(paths),
        "class_names": list(CLASS_NAMES),
        "seed": args.seed,
    }
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote lists under: {out_root}")


if __name__ == "__main__":
    main()
