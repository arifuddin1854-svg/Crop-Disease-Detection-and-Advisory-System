"""
Image validation, preprocessing, leaf-likelihood estimation, and Grad-CAM
explainability utilities using Pillow, OpenCV, NumPy, and TensorFlow.
"""

from pathlib import Path
from typing import Optional, Tuple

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


def estimate_leaf_likelihood(rgb_array: np.ndarray) -> float:
    """
    Estimate the fraction-based likelihood [0.0, 1.0] that an image contains
    plant foliage (healthy greens, yellowing chlorosis, or brown/rust lesions).
    """
    resized = cv2.resize(rgb_array, (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    green_mask = (h >= 22) & (h <= 95) & (s >= 25) & (v >= 25)
    lesion_mask = (h >= 8) & (h < 22) & (s >= 35) & (v >= 25)
    plant_ratio = float(np.mean(green_mask | lesion_mask))

    # Scale smoothly so >= 20% plant pixels yields 1.0, < 6% signals very low likelihood
    return round(min(1.0, plant_ratio / 0.20), 3)


def validate_and_preprocess_image(
    image_path: Path,
    img_size: Tuple[int, int] = (160, 160),
    preprocess_mode: str = "mobilenet_v2",
) -> Tuple[np.ndarray, dict]:
    """
    Validate an uploaded image with Pillow & OpenCV and preprocess it for the CNN.

    Returns:
        batch_array: Float32 numpy array of shape (1, height, width, 3)
        image_meta: Dict containing width, height, target_size, and leaf_likelihood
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

    resized = cv2.resize(rgb_array, img_size, interpolation=cv2.INTER_AREA)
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

        # Locate nested backbone model (e.g. MobileNetV2) or last Conv2D layer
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
                # Skip augmentation layers at inference and pass straight into backbone
                backbone = model.layers[backbone_idx]
                conv_outputs = backbone(x, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
                for layer in model.layers[backbone_idx + 1 :]:
                    x = layer(x, training=False)
            elif last_conv_idx is not None:
                for idx, layer in enumerate(model.layers[: last_conv_idx + 1]):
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

        # Overlay heatmap onto the original image using OpenCV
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
