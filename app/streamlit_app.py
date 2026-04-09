"""
streamlit_app.py
----------------
Simple Streamlit web app for NeuroVision.

Usage:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# Streamlit runs this file as a script, so the project root may not be on sys.path.
# Add project root to sys.path so imports like `training.*` and `app.*` work reliably.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.inference import predict_image, preprocess_image_for_inference  # noqa: E402
from training.config import SAVED_MODELS_DIR, PROJECT_ROOT  # noqa: E402
from models import (  # noqa: E402
    build_efficientnetb0_model,
    build_resnet50_model,
    build_vgg16_model,
    build_densenet121_model,
    build_densenet121_transfer_model,
    build_custom_cnn,
)
from models.unet_segmentation import build_unet  # noqa: E402


def _build_model_by_name(name: str):
    """Return build function for model name."""
    name = name.lower()
    if "efficientnet" in name:
        return build_efficientnetb0_model
    if "resnet" in name:
        return build_resnet50_model
    if "vgg" in name:
        return build_vgg16_model
    if "densenet" in name:
        return build_densenet121_model
    if "custom" in name:
        return build_custom_cnn
    return build_efficientnetb0_model


@st.cache_resource
def get_model():
    """
    Get the model - try loading full model, then weights+architecture, else build fresh.
    """
    import tensorflow as tf

    # 1) Try full saved models (prefer high-accuracy DenseNet transfer model)
    full_models = [
        "densenet121_high_acc_full.h5",
        "densenet121_high_acc_full.keras",
        "efficientnetb0_manual_best_full.h5",
        "efficientnetb0_best_val_loss.h5",
        "efficientnetb0_final.h5",
        "efficientnetb0_complete.h5",
    ]
    for name in full_models:
        path = os.path.join(SAVED_MODELS_DIR, name)
        if os.path.isfile(path):
            try:
                model = tf.keras.models.load_model(path)
                return model, f"Loaded: {name}"
            except Exception:
                continue

    # 2) Try weights-only files (from train_models_sequential.py)
    path_ha = os.path.join(SAVED_MODELS_DIR, "densenet121_high_acc_best.weights.h5")
    if os.path.isfile(path_ha):
        try:
            m = build_densenet121_transfer_model(learning_rate=1e-5, train_base=True)
            m.load_weights(path_ha)
            return m, "Loaded weights: densenet121_high_acc_best.weights.h5 (transfer)"
        except Exception:
            pass

    weights_candidates = [
        ("efficientnetb0_weights.h5", "EfficientNetB0"),
        ("resnet50_weights.h5", "ResNet50"),
        ("vgg16_weights.h5", "VGG16"),
        ("densenet121_weights.h5", "DenseNet121"),
        ("customcnn_weights.h5", "CustomCNN"),
    ]
    for wfile, model_name in weights_candidates:
        path = os.path.join(SAVED_MODELS_DIR, wfile)
        if os.path.isfile(path):
            try:
                build_fn = _build_model_by_name(model_name)
                model = build_fn(learning_rate=1e-4)
                model.load_weights(path)
                return model, f"Loaded weights: {wfile}"
            except Exception:
                continue

    # 3) Fallback: fresh model (random weights)
    model = build_efficientnetb0_model(learning_rate=1e-4)
    return model, "Using fresh model (random weights - train for accurate predictions)"


@st.cache_resource
def get_unet_model():
    """Load U-Net segmentation model if available."""
    import tensorflow as tf
    
    # Try to load trained U-Net
    unet_paths = [
        os.path.join(PROJECT_ROOT, "dataset", "segmentation", "unet_disc_cup_full.h5"),
        os.path.join(SAVED_MODELS_DIR, "unet_disc_cup_full.h5"),
    ]
    
    for unet_path in unet_paths:
        if os.path.isfile(unet_path):
            try:
                unet = tf.keras.models.load_model(unet_path, compile=False)
                return unet, True
            except Exception:
                continue
    
    # Return a fresh U-Net (will give random predictions but won't crash)
    unet = build_unet(num_classes=2)
    return unet, False


def segment_image(image_path: str, unet_model) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Segment optic disc and cup from fundus image.
    
    Returns:
        disc_mask: binary mask for optic disc
        cup_mask: binary mask for optic cup
        cdr: cup-to-disc ratio (vertical diameter)
    """
    img_array = preprocess_image_for_inference(image_path)
    seg_pred = unet_model.predict(img_array, verbose=0)[0]  # H x W x 2
    
    disc_mask = (seg_pred[..., 0] > 0.5).astype(np.float32)
    cup_mask = (seg_pred[..., 1] > 0.5).astype(np.float32)
    
    # Compute vertical diameter for CDR
    def vertical_diameter(mask):
        rows = np.where(mask.sum(axis=1) > 0)[0]
        if len(rows) == 0:
            return 0.0
        return float(rows[-1] - rows[0] + 1)
    
    disc_h = vertical_diameter(disc_mask)
    cup_h = vertical_diameter(cup_mask)
    cdr = cup_h / disc_h if disc_h > 0 else 0.0
    
    return disc_mask, cup_mask, cdr


def visualize_segmentation(img_array: np.ndarray, disc_mask: np.ndarray, cup_mask: np.ndarray, cdr: float) -> Image.Image:
    """Create visualization overlay of segmentation on original image."""
    import cv2
    
    # Convert image to uint8
    img_uint8 = (img_array * 255).astype(np.uint8)
    
    # Create colored overlays
    disc_overlay = img_uint8.copy()
    cup_overlay = img_uint8.copy()
    
    # Green for disc, Red for cup
    disc_overlay[disc_mask > 0.5] = [0, 255, 0]  # Green
    cup_overlay[cup_mask > 0.5] = [255, 0, 0]  # Red
    
    # Blend overlays
    combined = img_uint8.copy()
    combined[disc_mask > 0.5] = [0, 255, 0]
    combined[cup_mask > 0.5] = [255, 0, 0]
    
    # Blend with original (50% opacity)
    overlay = cv2.addWeighted(img_uint8, 0.5, combined, 0.5, 0)
    
    return Image.fromarray(overlay)


def get_optic_disc_with_vessels(
    img_array: np.ndarray, disc_mask: np.ndarray, pad: int = 15
) -> tuple[Image.Image, Image.Image]:
    """
    Extract optic disc region and enhance vessels/nerves (blood vessels visible
    at the optic nerve head). Returns (disc_crop_rgb, disc_crop_vessels_highlighted).
    """
    import cv2
    
    img_uint8 = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)
    disc_bin = (disc_mask > 0.5).astype(np.uint8)
    
    # Bounding box of optic disc
    ys, xs = np.where(disc_bin > 0)
    if len(xs) == 0 or len(ys) == 0:
        return Image.fromarray(img_uint8), Image.fromarray(img_uint8)
    
    x_min, x_max = max(0, xs.min() - pad), min(img_uint8.shape[1], xs.max() + 1 + pad)
    y_min, y_max = max(0, ys.min() - pad), min(img_uint8.shape[0], ys.max() + 1 + pad)
    
    # Crop to disc region
    crop = img_uint8[y_min:y_max, x_min:x_max]
    
    # Green channel: vessels are dark and most visible here
    green = crop[:, :, 1]
    
    # CLAHE to enhance contrast (vessels and nerve head structures)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    green_enhanced = clahe.apply(green)
    
    # Vessel-like structures: dark ridges (invert so vessels appear bright for overlay)
    inverted = 255 - green_enhanced
    # Optional: mild opening to emphasize line-like vessels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    vessels_emph = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel)
    
    # RGB crop for "normal" view
    crop_rgb = crop.copy()
    
    # Vessel-highlighted view: use enhanced green as luminance, keep color hint
    crop_vessels = crop.copy()
    # Replace green channel with enhanced; vessels (dark in green) stay dark, nerve head brighter
    crop_vessels[:, :, 1] = green_enhanced
    crop_vessels[:, :, 0] = np.clip(crop_vessels[:, :, 0] * 0.9 + green_enhanced.astype(np.float32) * 0.1, 0, 255).astype(np.uint8)
    crop_vessels[:, :, 2] = np.clip(crop_vessels[:, :, 2] * 0.9 + green_enhanced.astype(np.float32) * 0.1, 0, 255).astype(np.uint8)
    
    # Second image: overlay vessel emphasis in cyan so nerves/vessels stand out
    overlay_vessels = crop_rgb.copy().astype(np.int32)
    vessel_mask = (vessels_emph > 200)
    if np.any(vessel_mask):
        overlay_vessels[vessel_mask, 0] = np.minimum(255, overlay_vessels[vessel_mask, 0] + 30)
        overlay_vessels[vessel_mask, 1] = np.minimum(255, overlay_vessels[vessel_mask, 1] + 50)
        overlay_vessels[vessel_mask, 2] = np.minimum(255, overlay_vessels[vessel_mask, 2] + 80)
    overlay_vessels = np.clip(overlay_vessels, 0, 255).astype(np.uint8)
    
    return Image.fromarray(crop_rgb), Image.fromarray(overlay_vessels)


def main():
    st.set_page_config(
        page_title="NeuroVision – Glaucoma Detection",
        page_icon="🧠",
        layout="centered",
    )

    st.title("NeuroVision: Glaucoma Detection from Retinal Fundus Images")
    st.markdown(
        """
        This demo uses a deep learning model to classify retinal fundus images as:

        - **Glaucoma Detected**
        - **Normal Eye**

        **Note**: This tool is for research and educational purposes only and is **not** a medical device.
        """
    )

    # Load or build model
    with st.spinner("Loading model..."):
        model, model_status = get_model()
    
    if "random weights" in model_status.lower():
        st.warning(f"⚠️ {model_status}")
        st.info("💡 For accurate predictions, train a model first using: `python -m training.manual_train_efficientnet --epochs 10`")
    else:
        st.success(f"✅ {model_status}")

    uploaded_file = st.file_uploader(
        "Upload a retinal fundus image", type=["png", "jpg", "jpeg", "tif", "tiff"]
    )

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        if st.button("Run Prediction", type="primary"):
            with st.spinner("Running inference..."):
                import tempfile

                tmp_dir = tempfile.gettempdir()
                tmp_path = os.path.join(tmp_dir, "neurovision_tmp_img.png")
                img.save(tmp_path)

                label, confidence, class_probs = predict_image(model, tmp_path)

            st.subheader("Prediction Result")
            if "Glaucoma" in label:
                st.error(f"**{label}**")
            else:
                st.success(f"**{label}**")
            st.write(f"**Confidence:** {confidence:.4f} ({confidence*100:.2f}%)")

            st.subheader("Class Probabilities")
            for cls, prob in class_probs.items():
                st.write(f"- **{cls}**: {prob:.4f} ({prob*100:.2f}%)")
            
            # Show segmentation if Glaucoma detected
            if "Glaucoma" in label:
                st.subheader("🔍 Optic Disc & Cup Segmentation")
                with st.spinner("Running segmentation..."):
                    unet_model, is_trained = get_unet_model()
                    if not is_trained:
                        st.warning("⚠️ Using untrained U-Net model. Train segmentation model for accurate results.")
                    
                    img_array = preprocess_image_for_inference(tmp_path)[0]  # Remove batch dim
                    disc_mask, cup_mask, cdr = segment_image(tmp_path, unet_model)
                    
                    seg_vis = visualize_segmentation(img_array, disc_mask, cup_mask, cdr)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(seg_vis, caption=f"Segmentation Overlay (CDR: {cdr:.3f})", use_column_width=True)
                    with col2:
                        # Show individual masks
                        import matplotlib.pyplot as plt
                        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                        axes[0].imshow(disc_mask, cmap="gray")
                        axes[0].set_title("Optic Disc")
                        axes[0].axis("off")
                        axes[1].imshow(cup_mask, cmap="gray")
                        axes[1].set_title("Optic Cup")
                        axes[1].axis("off")
                        st.pyplot(fig)
                    
                    st.info(f"**Cup-to-Disc Ratio (CDR): {cdr:.3f}** - Higher CDR indicates increased glaucoma risk.")
                    
                    # Optic disc with nerves/vessels (blood vessels at nerve head)
                    st.subheader("🔬 Optic disc & nerve structures (vessels)")
                    disc_crop_rgb, disc_crop_vessels = get_optic_disc_with_vessels(img_array, disc_mask)
                    v1, v2 = st.columns(2)
                    with v1:
                        st.image(disc_crop_rgb, caption="Optic disc region (crop)", use_column_width=True)
                    with v2:
                        st.image(disc_crop_vessels, caption="Vessels / nerve structures highlighted in optic disc", use_column_width=True)
                    st.caption("Blood vessels at the optic nerve head are the main visible structures related to the optic nerve in fundus images.")


if __name__ == "__main__":
    main()

