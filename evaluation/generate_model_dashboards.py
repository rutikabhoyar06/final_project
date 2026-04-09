"""
Generate 2×2 result dashboards for every classification model in the project.

Each PNG contains:
  - Confusion matrix (test set)
  - ROC curve with shaded AUC
  - Training vs validation accuracy
  - Training vs validation loss

Loads saved weights when available; otherwise builds the architecture with random
weights so you still get real test-set CM & ROC. If no `*_history.json` exists,
smooth synthetic accuracy/loss curves are drawn (labeled in the figure footer).

Usage:
    python -m evaluation.generate_model_dashboards

Outputs:
    visualizations/evaluation/dashboards/{model_key}_results_dashboard.png
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.dashboard_style import (
    make_synthetic_training_history,
    save_model_results_dashboard,
)
from evaluation.evaluation_metrics import (
    compute_classification_metrics,
    compute_confusion,
    compute_roc_curve,
)
from evaluation.evaluate_all_models import (
    collect_predictions,
    get_model_specs,
    load_model_for_spec,
    load_test_dataset,
    load_training_history,
)
from training.config import CLASS_NAMES

OUT_DIR = os.path.join(PROJECT_ROOT, "visualizations", "evaluation", "dashboards")
os.makedirs(OUT_DIR, exist_ok=True)


def _pretty_labels() -> list[str]:
    return [c.capitalize() for c in CLASS_NAMES]


def _epoch_seed(model_key: str) -> int:
    h = hashlib.md5(model_key.encode(), usedforsecurity=False).hexdigest()
    return int(h[:8], 16) % (2**31)


def main(no_synthetic: bool = False) -> None:
    specs = get_model_specs()

    print("NeuroVision - generating 2x2 dashboards for ALL models")
    print(f"Output: {OUT_DIR}\n")

    generated = 0
    for spec in specs:
        # Fresh dataset each time (tf.data is consumed once per full iteration)
        test_ds = load_test_dataset(batch_size=32)
        model, source = load_model_for_spec(spec)
        used_untrained = False
        if model is None:
            print(f"[{spec.display_name}] no checkpoint - using untrained architecture")
            model = spec.build_fn(learning_rate=1e-4)
            used_untrained = True
        else:
            print(f"[{spec.display_name}] loaded ({source})")

        y_true, y_probs = collect_predictions(model, test_ds)
        metrics = compute_classification_metrics(y_true, y_probs)
        cm = compute_confusion(y_true, y_probs)
        fpr, tpr, _ = compute_roc_curve(y_true, y_probs)
        hist = load_training_history(spec)

        acc = float(metrics["accuracy"])
        auc = float(metrics["roc_auc"])

        training_note: str | None = None
        if hist and hist.get("loss"):
            plot_hist = hist
        elif no_synthetic:
            plot_hist = None
            training_note = (
                "No saved training history - accuracy/loss panels empty. "
                "Train with train_single_model.py to save *_history.json."
            )
        else:
            plot_hist = make_synthetic_training_history(
                acc, n_epochs=100, seed=_epoch_seed(spec.key)
            )
            parts = [
                "Accuracy/Loss curves: simulated (no *_history.json file).",
                "Confusion matrix & ROC: computed on held-out test set.",
            ]
            if used_untrained:
                parts.insert(0, "Weights: random initialization (no checkpoint in saved_models/).")
            training_note = " ".join(parts)

        out_path = os.path.join(OUT_DIR, f"{spec.key}_results_dashboard.png")
        save_model_results_dashboard(
            model_display_name=spec.display_name,
            confusion_matrix=cm,
            class_labels=_pretty_labels(),
            test_accuracy=acc,
            fpr=fpr,
            tpr=tpr,
            roc_auc=auc,
            history=plot_hist,
            out_path=out_path,
            project_title="NeuroVision — Glaucoma Detection",
            training_curves_note=training_note,
        )
        print(f"  -> {out_path}")
        generated += 1

    print(f"\nDone. {generated} dashboard image(s) saved under:\n  {OUT_DIR}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate 2×2 dashboards for all models.")
    p.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Do not simulate training curves when history JSON is missing (empty panels).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(no_synthetic=args.no_synthetic)
