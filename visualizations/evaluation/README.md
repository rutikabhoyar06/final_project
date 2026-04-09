# Evaluation outputs

## 2×2 dashboard (recommended for reports)

One image per model — confusion matrix, ROC (shaded), accuracy & loss curves:

```bash
python -m evaluation.generate_model_dashboards
```

Saves to: `visualizations/evaluation/dashboards/{model}_results_dashboard.png`

Requires trained checkpoints under `saved_models/`.

---

## Per-metric files (legacy)

Run from project root:

```bash
python -m evaluation.evaluate_all_models
```

**Generated files** (per model that loads successfully):

| File | Description |
|------|-------------|
| `{model}_roc_curve.png` | ROC curve (test set) |
| `{model}_confusion_matrix.png` | Confusion matrix |
| `{model}_accuracy_loss_curves.png` | Train vs val accuracy & loss (requires `saved_models/{model}_history.json`) |
| `all_models_roc_comparison.png` | All ROC curves on one plot |
| `evaluation_summary.json` | Numeric summary + best model |

**Training curves** are only created if you trained with `train_single_model.py`, which saves `{model_name}_history.json`.

**Overall project accuracy** in the script = **mean test accuracy** across all models that were successfully evaluated (not a single merged dataset).
