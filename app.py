"""
Flask Web Application for Crop Disease Detection and Advisory System.

Connects the Bootstrap frontend with a trained TensorFlow/Keras CNN model
and OpenCV/Pillow image preprocessing pipeline to detect crop diseases
from leaf images and provide actionable farmer advisories.
"""

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from werkzeug.utils import secure_filename

from disease_info import format_class_label, get_disease_advisory
from image_utils import is_allowed_filename, validate_and_preprocess_image

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
SAMPLES_FOLDER = BASE_DIR / "static" / "samples"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "crop_disease_model.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Predictions below 60% confidence are flagged as uncertain instead of presenting
# a low-confidence guess as a definitive diagnosis.
CONFIDENCE_THRESHOLD = 0.60

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY", "crop-disease-advisory-local-dev-key"
)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
SAMPLES_FOLDER.mkdir(parents=True, exist_ok=True)

# Cached model artifacts loaded on demand
_cached_model: Optional[tf.keras.Model] = None
_cached_classes: Optional[List[str]] = None
_cached_metadata: Optional[Dict[str, Any]] = None


def load_model_artifacts() -> Tuple[Optional[tf.keras.Model], List[str], Dict[str, Any]]:
    """Load the saved CNN model, class labels, and training metadata if available."""
    global _cached_model, _cached_classes, _cached_metadata

    if _cached_model is not None and _cached_classes is not None and _cached_metadata is not None:
        return _cached_model, _cached_classes, _cached_metadata

    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None, [], {}

    _cached_model = tf.keras.models.load_model(str(MODEL_PATH))
    _cached_classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if METADATA_PATH.exists():
        _cached_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        _cached_metadata = {
            "img_size": 160,
            "preprocess_mode": "mobilenet_v2",
            "num_classes": len(_cached_classes),
        }
    return _cached_model, _cached_classes, _cached_metadata


def get_model_summary_info() -> Dict[str, Any]:
    """Read model metadata without forcing a full model load on the home page."""
    if METADATA_PATH.exists() and CLASS_NAMES_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        return {
            "model_ready": MODEL_PATH.exists(),
            "num_classes": len(classes),
            "classes": [format_class_label(c) for c in classes],
            "raw_classes": classes,
            "metadata": meta,
        }
    return {
        "model_ready": False,
        "num_classes": 0,
        "classes": [],
        "raw_classes": [],
        "metadata": {},
    }


def list_sample_images() -> List[Dict[str, str]]:
    """Return available sample leaf images from static/samples/."""
    samples: List[Dict[str, str]] = []
    if not SAMPLES_FOLDER.exists():
        return samples
    for file_path in sorted(SAMPLES_FOLDER.iterdir()):
        if file_path.is_file() and is_allowed_filename(file_path.name):
            label = file_path.stem.replace("_", " ").title()
            samples.append(
                {
                    "filename": file_path.name,
                    "label": label,
                    "url": url_for("static", filename=f"samples/{file_path.name}"),
                }
            )
    return samples


def run_disease_prediction(image_path: Path) -> Dict[str, Any]:
    """Validate, preprocess, and classify an image using the trained CNN."""
    model, class_names, metadata = load_model_artifacts()
    if model is None or not class_names:
        raise RuntimeError(
            "Trained CNN model not found. Please run 'python download_dataset.py' "
            "and 'python train_model.py' first to generate model/crop_disease_model.h5."
        )

    img_dim = int(metadata.get("img_size", 160))
    preprocess_mode = str(metadata.get("preprocess_mode", "mobilenet_v2"))

    batch_array, image_meta = validate_and_preprocess_image(
        image_path=image_path,
        img_size=(img_dim, img_dim),
        preprocess_mode=preprocess_mode,
    )

    probabilities = model.predict(batch_array, verbose=0)[0]
    sorted_indices = np.argsort(probabilities)[::-1]

    top_idx = int(sorted_indices[0])
    top_prob = float(probabilities[top_idx])
    top_class = class_names[top_idx]
    confidence_pct = round(top_prob * 100.0, 2)

    top_predictions = []
    for idx in sorted_indices[:3]:
        cls_key = class_names[int(idx)]
        top_predictions.append(
            {
                "raw_label": cls_key,
                "label": format_class_label(cls_key),
                "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
            }
        )

    is_uncertain = top_prob < CONFIDENCE_THRESHOLD
    advisory = get_disease_advisory(top_class)

    return {
        "raw_label": top_class,
        "confidence": confidence_pct,
        "confidence_threshold": round(CONFIDENCE_THRESHOLD * 100.0, 0),
        "is_uncertain": is_uncertain,
        "top_predictions": top_predictions,
        "image_meta": image_meta,
        "advisory": advisory,
        "model_metadata": metadata,
    }


@app.route("/")
def home():
    """Render the agricultural home page."""
    model_info = get_model_summary_info()
    return render_template("index.html", model_info=model_info)


@app.route("/detect")
def detect():
    """Render the leaf image upload & preview page."""
    model_info = get_model_summary_info()
    samples = list_sample_images()
    return render_template("detect.html", model_info=model_info, samples=samples)


@app.route("/diseases")
def diseases():
    """Render the supported crops and disease advisory reference library."""
    model_info = get_model_summary_info()
    raw_classes = model_info["raw_classes"]
    entries = []
    for raw_label in raw_classes:
        info = get_disease_advisory(raw_label)
        entries.append({"raw_label": raw_label, **info})
    return render_template("diseases.html", entries=entries, model_info=model_info)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle leaf image upload or sample selection and render the results dashboard."""
    uploaded_file = request.files.get("leaf_image")
    sample_filename = (request.form.get("sample_filename") or "").strip()

    saved_path: Optional[Path] = None
    image_rel_url = ""

    if uploaded_file and uploaded_file.filename:
        original_name = secure_filename(uploaded_file.filename)
        if not is_allowed_filename(original_name):
            flash(
                "Unsupported file format. Please upload a JPG, JPEG, or PNG leaf image.",
                "danger",
            )
            return redirect(url_for("detect"))

        unique_name = f"{uuid.uuid4().hex[:12]}_{original_name}"
        saved_path = UPLOAD_FOLDER / unique_name
        uploaded_file.save(str(saved_path))
        image_rel_url = url_for("static", filename=f"uploads/{unique_name}")

    elif sample_filename:
        safe_sample = secure_filename(sample_filename)
        sample_src = SAMPLES_FOLDER / safe_sample
        if not sample_src.exists() or not is_allowed_filename(safe_sample):
            flash("Selected sample image was not found.", "danger")
            return redirect(url_for("detect"))

        unique_name = f"sample_{uuid.uuid4().hex[:8]}_{safe_sample}"
        saved_path = UPLOAD_FOLDER / unique_name
        shutil.copy2(sample_src, saved_path)
        image_rel_url = url_for("static", filename=f"uploads/{unique_name}")

    else:
        flash("Please select or drag-and-drop a leaf image before predicting.", "warning")
        return redirect(url_for("detect"))

    try:
        result = run_disease_prediction(saved_path)
    except ValueError as val_err:
        # Remove invalid file from uploads
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        flash(str(val_err), "danger")
        return redirect(url_for("detect"))
    except RuntimeError as rt_err:
        flash(str(rt_err), "danger")
        return redirect(url_for("detect"))
    except Exception as exc:
        app.logger.exception("Unexpected prediction failure: %s", exc)
        flash(
            "An unexpected error occurred while analyzing the image. Please try another leaf photo.",
            "danger",
        )
        return redirect(url_for("detect"))

    return render_template(
        "result.html",
        image_url=image_rel_url,
        result=result,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint for programmatic testing and integration."""
    uploaded_file = request.files.get("leaf_image")
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({"error": "No 'leaf_image' file provided."}), 400

    original_name = secure_filename(uploaded_file.filename)
    if not is_allowed_filename(original_name):
        return (
            jsonify({"error": "Unsupported file format. Allowed formats: JPG, JPEG, PNG."}),
            400,
        )

    unique_name = f"api_{uuid.uuid4().hex[:12]}_{original_name}"
    saved_path = UPLOAD_FOLDER / unique_name
    uploaded_file.save(str(saved_path))

    try:
        result = run_disease_prediction(saved_path)
    except ValueError as val_err:
        saved_path.unlink(missing_ok=True)
        return jsonify({"error": str(val_err)}), 400
    except RuntimeError as rt_err:
        return jsonify({"error": str(rt_err)}), 503

    return jsonify(
        {
            "image_url": url_for("static", filename=f"uploads/{unique_name}"),
            **result,
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    """Handle oversized image uploads gracefully."""
    flash("The selected file exceeds the 8 MB limit. Please upload a smaller image.", "danger")
    return redirect(url_for("detect"))


@app.errorhandler(404)
def page_not_found(_error):
    """Render clean 404 page."""
    return render_template("404.html"), 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
