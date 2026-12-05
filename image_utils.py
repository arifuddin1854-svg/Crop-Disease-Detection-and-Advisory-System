"""
Image validation and preprocessing utilities using Pillow and OpenCV.

Shared by both training/evaluation utilities and the Flask prediction backend
to ensure identical preprocessing during training and inference.
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def is_allowed_filename(filename: str) -> bool:
    """Check whether filename has a supported image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_and_preprocess_image(
    image_path: Path,
    img_size: Tuple[int, int] = (160, 160),
    preprocess_mode: str = "mobilenet_v2",
) -> Tuple[np.ndarray, dict]:
    """
    Validate an uploaded image with Pillow & OpenCV and preprocess it for the CNN.

    Returns:
        batch_array: Float32 numpy array of shape (1, height, width, 3)
        image_meta: Dict containing width, height, channels, and mode
    Raises:
        ValueError: If the file is corrupted, unreadable, too small, or blank.
    """
    if not image_path.exists() or image_path.stat().st_size == 0:
        raise ValueError("The uploaded file is empty or could not be found.")

    # Step 1: Verify image structure with Pillow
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

    # Step 2: Check for blank / solid-color images using OpenCV
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    if float(np.std(gray)) < 5.0:
        raise ValueError(
            "The uploaded image appears blank or uniform. "
            "Please upload a clear photograph of a crop leaf."
        )

    # Step 3: Resize smoothly with OpenCV INTER_AREA and apply model normalization
    resized = cv2.resize(rgb_array, img_size, interpolation=cv2.INTER_AREA)
    float_img = resized.astype(np.float32)

    if preprocess_mode == "mobilenet_v2":
        # Maps [0, 255] -> [-1.0, 1.0]
        normalized = (float_img / 127.5) - 1.0
    else:
        # Maps [0, 255] -> [0.0, 1.0]
        normalized = float_img / 255.0

    batch_array = np.expand_dims(normalized, axis=0)
    image_meta = {
        "width": orig_width,
        "height": orig_height,
        "target_size": f"{img_size[0]}x{img_size[1]}",
    }
    return batch_array, image_meta
