"""
Generate architecture visualization images for all NeuroVision models.

Outputs PNG files to: visualizations/models/

Requirements for full graph plots:
    pip install pydot graphviz
    (Graphviz must be installed on the system PATH)

Usage:
    python -m evaluation.generate_model_visualizations
"""

from __future__ import annotations

import os
import sys

# Project root on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "visualizations", "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _plot_keras_model(model, name: str, dpi: int = 96) -> str | None:
    """Save plot_model PNG if pydot/graphviz available."""
    try:
        from tensorflow.keras.utils import plot_model
    except ImportError:
        return None

    path = os.path.join(OUTPUT_DIR, f"{name}_architecture.png")
    try:
        plot_model(
            model,
            to_file=path,
            show_shapes=True,
            show_dtype=False,
            show_layer_names=True,
            rankdir="TB",
            dpi=dpi,
            expand_nested=True,
        )
        return path
    except Exception as e:
        print(f"  [skip plot_model for {name}] {e}")
        return None


def _save_text_summary(model, name: str) -> str:
    """Always save a text summary of the model."""
    path = os.path.join(OUTPUT_DIR, f"{name}_summary.txt")
    lines: list[str] = []
    model.summary(print_fn=lambda s: lines.append(s))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def _matplotlib_architecture_overview(model, name: str) -> str | None:
    """
    Text-based architecture overview (no Graphviz required).
    Shows input/output shapes, total params, and layer names.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    lines: list[str] = []
    model.summary(print_fn=lambda s: lines.append(s))
    summary_text = "\n".join(lines[:80])  # avoid huge figures
    if len(lines) > 80:
        summary_text += "\n... (truncated)"

    inp = model.input_shape if hasattr(model, "input_shape") else "N/A"
    out = model.output_shape if hasattr(model, "output_shape") else "N/A"
    try:
        total = model.count_params()
    except Exception:
        total = 0

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.axis("off")
    title = f"{name}\nInput: {inp}  |  Output: {out}  |  Params: {total:,} ({total/1e6:.2f}M)"
    ax.set_title(title, fontsize=11, fontfamily="monospace", loc="left")
    ax.text(
        0.02,
        0.98,
        summary_text,
        transform=ax.transAxes,
        fontsize=7,
        fontfamily="monospace",
        verticalalignment="top",
        wrap=True,
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{name}_architecture_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def _matplotlib_layer_bar(model, name: str) -> str | None:
    """Simple bar chart: parameter count per layer (top 20 layers by params)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    layers_info = []
    for layer in model.layers:
        try:
            n = layer.count_params()
        except Exception:
            n = 0
        layers_info.append((layer.name[:40], n))

    layers_info.sort(key=lambda x: x[1], reverse=True)
    top = layers_info[:20]
    if not top:
        return None

    names = [t[0] for t in top]
    params = [t[1] for t in top]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(names)), params, color="steelblue")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Parameters")
    ax.set_title(f"{name} — top 20 layers by parameter count")
    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{name}_top_layers_params.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main() -> None:
    from models import (
        build_efficientnetb0_model,
        build_resnet50_model,
        build_vgg16_model,
        build_densenet121_model,
        build_custom_cnn,
    )
    from models.unet_segmentation import build_unet

    models_to_build = [
        ("efficientnetb0", lambda: build_efficientnetb0_model(learning_rate=1e-4)),
        ("resnet50", lambda: build_resnet50_model(learning_rate=1e-4)),
        ("vgg16", lambda: build_vgg16_model(learning_rate=1e-4)),
        ("densenet121", lambda: build_densenet121_model(learning_rate=1e-4)),
        ("custom_cnn", lambda: build_custom_cnn(learning_rate=1e-4)),
        ("unet_disc_cup", lambda: build_unet(num_classes=2)),
    ]

    print(f"Output directory: {OUTPUT_DIR}\n")

    for name, build_fn in models_to_build:
        print(f"Building {name}...")
        model = build_fn()
        txt = _save_text_summary(model, name)
        print(f"  Summary: {txt}")

        png = _plot_keras_model(model, name)
        if png:
            print(f"  Architecture PNG (Graphviz): {png}")
        else:
            overview = _matplotlib_architecture_overview(model, name)
            if overview:
                print(f"  Architecture overview PNG (matplotlib): {overview}")

        bar = _matplotlib_layer_bar(model, name)
        if bar:
            print(f"  Params bar chart: {bar}")

    # Combined overview figure (model names + total params)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = []
        for name, build_fn in models_to_build:
            m = build_fn()
            try:
                total = m.count_params()
            except Exception:
                total = 0
            rows.append((name, total))

        fig, ax = plt.subplots(figsize=(10, 5))
        names = [r[0] for r in rows]
        totals = [r[1] for r in rows]
        ax.bar(names, totals, color="teal", edgecolor="black")
        ax.set_ylabel("Total parameters")
        ax.set_title("NeuroVision — all models (parameter count)")
        ax.tick_params(axis="x", rotation=25)
        for i, v in enumerate(totals):
            ax.text(i, v, f"{v/1e6:.2f}M", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        overview_path = os.path.join(OUTPUT_DIR, "all_models_parameter_overview.png")
        plt.savefig(overview_path, dpi=150)
        plt.close()
        print(f"\nOverview: {overview_path}")
    except Exception as e:
        print(f"Overview chart skipped: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
