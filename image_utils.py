"""
Image validation, preprocessing, leaf-likelihood estimation, infected leaf area
severity analysis, optional background removal, and Grad-CAM explainability.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def is_allowed_filename(filename: str) -> bool:
    """Check whether filename has a supported image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _plant_masks_hsv(rgb_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute boolean masks for healthy green tissue and symptomatic lesion tissue."""
    hsv = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Healthy chlorophyll greens
    healthy_mask = (h >= 28) & (h <= 95) & (s >= 28) & (v >= 25)
    # Chlorosis (yellow), rust/blight (orange/brown), and dark necrotic spots on foliage
    lesion_mask = (
        ((h >= 6) & (h < 28) & (s >= 35) & (v >= 25))
        | ((h >= 0) & (h < 6) & (s >= 45) & (v >= 25) & (v <= 190))
    )
    return healthy_mask, lesion_mask


def estimate_leaf_likelihood(rgb_array: np.ndarray) -> float:
    """
    Estimate the fraction-based likelihood [0.0, 1.0] that an image contains
    plant foliage (healthy greens, yellowing chlorosis, or brown/rust lesions).
    """
    resized = cv2.resize(rgb_array, (160, 160), interpolation=cv2.INTER_AREA)
    healthy_mask, lesion_mask = _plant_masks_hsv(resized)
    plant_ratio = float(np.mean(healthy_mask | lesion_mask))
    return round(min(1.0, plant_ratio / 0.20), 3)


def analyze_leaf_severity(rgb_array: np.ndarray) -> Dict[str, object]:
    """
    Estimate the approximate percentage of leaf surface area showing disease
    lesions/chlorosis vs. healthy green tissue using OpenCV HSV segmentation.
    """
    resized = cv2.resize(rgb_array, (224, 224), interpolation=cv2.INTER_AREA)
    healthy_mask, lesion_mask = _plant_masks_hsv(resized)
    leaf_mask = (healthy_mask | lesion_mask).astype(np.uint8)

    # Morphological closing fills tiny interior spot holes in the leaf mask
    kernel = np.ones((5, 5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

    leaf_pixels = int(np.sum(leaf_mask > 0))
    total_pixels = int(leaf_mask.size)
    leaf_area_pct = round((leaf_pixels / total_pixels) * 100.0, 1) if total_pixels else 0.0

    if leaf_pixels == 0:
        return {
            "infected_pct": 0.0,
            "healthy_leaf_pct": 0.0,
            "leaf_area_pct": 0.0,
            "severity_stage": "Minimal / Trace (<5%)",
        }

    lesion_pixels = int(np.sum(lesion_mask & (leaf_mask > 0)))
    infected_pct = round(min(100.0, (lesion_pixels / leaf_pixels) * 100.0), 1)
    healthy_leaf_pct = round(max(0.0, 100.0 - infected_pct), 1)

    if infected_pct < 5.0:
        stage = "Minimal / Trace (<5%)"
    elif infected_pct < 15.0:
        stage = "Early Stage (5-15%)"
    elif infected_pct < 35.0:
        stage = "Moderate Spread (15-35%)"
    else:
        stage = "Severe Infection (>35%)"

    return {
        "infected_pct": infected_pct,
        "healthy_leaf_pct": healthy_leaf_pct,
        "leaf_area_pct": leaf_area_pct,
        "severity_stage": stage,
    }


def segment_leaf_background(rgb_array: np.ndarray) -> np.ndarray:
    """
    Isolate the foreground leaf region from cluttered outdoor backgrounds using
    HSV foliage masks + GrabCut refinement, placing it on a neutral gray canvas.
    """
    h, w = rgb_array.shape[:2]
    scale = 256.0 / max(h, w)
    small_w = max(64, int(w * scale))
    small_h = max(64, int(h * scale))
    small_rgb = cv2.resize(rgb_array, (small_w, small_h), interpolation=cv2.INTER_AREA)

    healthy_mask, lesion_mask = _plant_masks_hsv(small_rgb)
    fg_seed = healthy_mask | lesion_mask
    if float(np.mean(fg_seed)) < 0.05:
        return rgb_array

    # Build GrabCut initialization mask
    gc_mask = np.full((small_h, small_w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[fg_seed] = cv2.GC_PR_FGD

    # Dilated core is probable foreground; border margin is probable background
    kernel = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(fg_seed.astype(np.uint8), kernel, iterations=1)
    gc_mask[eroded > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR),
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            2,
            cv2.GC_INIT_WITH_MASK,
        )
        fg_binary = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0
        ).astype(np.uint8)
    except cv2.error:
        fg_binary = fg_seed.astype(np.uint8)

    # Keep original if segmentation stripped almost everything
    if float(np.mean(fg_binary)) < 0.05:
        return rgb_array

    fg_full = cv2.resize(fg_binary, (w, h), interpolation=cv2.INTER_NEAREST)
    fg_full_3c = np.repeat(fg_full[:, :, np.newaxis], 3, axis=2)
    neutral_bg = np.full_like(rgb_array, 165, dtype=np.uint8)
    return np.where(fg_full_3c == 1, rgb_array, neutral_bg)


def validate_and_preprocess_image(
    image_path: Path,
    img_size: Tuple[int, int] = (160, 160),
    preprocess_mode: str = "mobilenet_v2",
    remove_background: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    Validate an uploaded image with Pillow & OpenCV and preprocess it for the CNN.

    Returns:
        batch_array: Float32 numpy array of shape (1, height, width, 3)
        image_meta: Dict containing dimensions, leaf_likelihood, and leaf severity stats
    Raises:
        ValueError: If the file is corrupted, unreadable, too small, or blank.
    """
    if not image_path.exists() or image_path.stat().st_size == 0:
        raise ValueError("The uploaded file is empty or could not be found.")

    try:
        with Image.open(image_path) as pil_img:
            pil_img.verify()
        with Image.open(image_path) as pil_img:
            rgb_img = pil_img.convert("RGB")
            orig_width, orig_height = rgb_img.size
            rgb_array = np.array(rgb_img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG photo."
        ) from exc

    if orig_width < 32 or orig_height < 32:
        raise ValueError(
            f"Image resolution ({orig_width}x{orig_height}) is too small. "
            "Please upload a clearer leaf image (at least 64x64 pixels)."
        )

    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    if float(np.std(gray)) < 5.0:
        raise ValueError(
            "The uploaded image appears blank or uniform. "
            "Please upload a clear photograph of a crop leaf."
        )

    leaf_likelihood = estimate_leaf_likelihood(rgb_array)
    severity_stats = analyze_leaf_severity(rgb_array)

    model_rgb = segment_leaf_background(rgb_array) if remove_background else rgb_array
    resized = cv2.resize(model_rgb, img_size, interpolation=cv2.INTER_AREA)
    float_img = resized.astype(np.float32)

    if preprocess_mode == "mobilenet_v2":
        normalized = (float_img / 127.5) - 1.0
    else:
        normalized = float_img / 255.0

    batch_array = np.expand_dims(normalized, axis=0)
    image_meta = {
        "width": orig_width,
        "height": orig_height,
        "target_size": f"{img_size[0]}x{img_size[1]}",
        "leaf_likelihood": leaf_likelihood,
        "background_removed": bool(remove_background),
        **severity_stats,
    }
    return batch_array, image_meta


def generate_gradcam_overlay(
    model: tf.keras.Model,
    batch_array: np.ndarray,
    original_image_path: Path,
    output_path: Path,
    class_index: int,
) -> Optional[Path]:
    """
    Generate a Grad-CAM heatmap overlay highlighting leaf regions that contributed
    most strongly to the predicted class, and save it to output_path.
    """
    try:
        img_tensor = tf.convert_to_tensor(batch_array, dtype=tf.float32)

        backbone_idx = None
        last_conv_idx = None
        for idx, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
                backbone_idx = idx
            elif isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_idx = idx

        with tf.GradientTape() as tape:
            x = img_tensor
            if backbone_idx is not None:
                backbone = model.layers[backbone_idx]
                conv_outputs = backbone(x, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
                for layer in model.layers[backbone_idx + 1 :]:
                    x = layer(x, training=False)
            elif last_conv_idx is not None:
                for layer in model.layers[: last_conv_idx + 1]:
                    if "random" in layer.name.lower() or "augmentation" in layer.name.lower():
                        continue
                    x = layer(x, training=False)
                conv_outputs = x
                tape.watch(conv_outputs)
                for layer in model.layers[last_conv_idx + 1 :]:
                    x = layer(x, training=False)
            else:
                return None

            class_score = x[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy().astype(np.float32)

        with Image.open(original_image_path) as pil_img:
            orig_rgb = np.array(pil_img.convert("RGB"))

        h, w = orig_rgb.shape[:2]
        heatmap_resized = cv2.resize(heatmap_np, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
        colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        blended = cv2.addWeighted(orig_rgb, 0.58, colored_rgb, 0.42, 0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(blended).save(output_path, format="PNG")
        return output_path
    except Exception:
        return None
