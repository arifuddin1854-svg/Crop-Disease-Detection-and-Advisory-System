"""
Flask Web Application for Crop Disease Detection and Advisory System (CropGuard AI).

Features:
- Dual TensorFlow Lite (low-RAM default) & Keras CNN inference across all 38 PlantVillage classes
- OpenCV/Pillow validation, foliage likelihood, symptomatic leaf area %, optional GrabCut
  background removal, and Grad-CAM visual heatmaps
- Honest uncertainty & non-leaf detection (confidence + entropy + foliage checks)
- Live Open-Meteo weather spread risk & spray-timing advisory
- Farmer-friendly localized advisories, SQLite scan history & accuracy feedback loop
- Unicode PDF advisory reports, PWA support, CSRF protection, and rate limiting
"""

import base64
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect
from werkzeug.utils import secure_filename

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from ai_edge_litert.interpreter import Interpreter as LiteInterpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter as LiteInterpreter
    except ImportError:
        LiteInterpreter = tf.lite.Interpreter if tf is not None else None

from database import (
    clear_scans,
    delete_scan,
    get_referenced_filenames,
    get_scan,
    get_scan_stats,
    init_db,
    list_scans,
    save_feedback,
    save_scan,
)
from disease_info import format_class_label, get_disease_advisory
from image_utils import (
    generate_gradcam_overlay,
    is_allowed_filename,
    validate_and_preprocess_image,
)
from pdf_report import build_advisory_pdf
from translations import (
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
    get_translations,
    localize_advisory,
)
from weather_service import fetch_weather_advisory

BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
UPLOAD_FOLDER = (
    Path("/tmp/cropguard_uploads") if IS_VERCEL else (BASE_DIR / "static" / "uploads")
)
SAMPLES_FOLDER = BASE_DIR / "static" / "samples"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "crop_disease_model.h5"
TFLITE_PATH = MODEL_DIR / "crop_disease_model.tflite"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

CONFIDENCE_THRESHOLD = 0.60
ENTROPY_THRESHOLD = 0.62
LEAF_LIKELIHOOD_THRESHOLD = 0.25
UPLOAD_RETENTION_HOURS = int(os.environ.get("UPLOAD_RETENTION_HOURS", "24"))
INFERENCE_BACKEND = os.environ.get("INFERENCE_BACKEND", "auto").lower()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY", "crop-disease-advisory-local-dev-key"
)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

csrf = CSRFProtect(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
SAMPLES_FOLDER.mkdir(parents=True, exist_ok=True)
init_db()

_cached_keras_model: Optional[Any] = None
_cached_tflite_interpreter: Optional[Any] = None
_cached_classes: Optional[List[str]] = None
_cached_metadata: Optional[Dict[str, Any]] = None


@app.before_request
def handle_language_param():
    """Persist optional ?lang= query parameter in the user session."""
    req_lang = request.args.get("lang")
    if req_lang and req_lang in TRANSLATIONS:
        session["lang"] = req_lang


def _active_lang() -> str:
    lang = session.get("lang", "en")
    return lang if lang in TRANSLATIONS else "en"


@app.context_processor
def inject_i18n():
    """Inject active language code and translation strings into all Jinja templates."""
    lang = _active_lang()
    return {
        "lang": lang,
        "t": get_translations(lang),
        "supported_languages": SUPPORTED_LANGUAGES,
    }


def _load_classes_and_meta() -> Tuple[List[str], Dict[str, Any]]:
    global _cached_classes, _cached_metadata
    if _cached_classes is not None and _cached_metadata is not None:
        return _cached_classes, _cached_metadata
    if not CLASS_NAMES_PATH.exists():
        return [], {}
    _cached_classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if METADATA_PATH.exists():
        _cached_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        _cached_metadata = {
            "img_size": 160,
            "preprocess_mode": "mobilenet_v2",
            "num_classes": len(_cached_classes),
        }
    return _cached_classes, _cached_metadata


def load_keras_model() -> Optional[Any]:
    """Lazily load Keras .h5 model (used for Keras inference and Grad-CAM heatmaps)."""
    global _cached_keras_model
    if tf is None:
        return None
    if _cached_keras_model is not None:
        return _cached_keras_model
    if not MODEL_PATH.exists():
        return None
    try:
        _cached_keras_model = tf.keras.models.load_model(str(MODEL_PATH))
    except Exception:
        return None
    return _cached_keras_model


def load_tflite_interpreter() -> Optional[Any]:
    """Lazily load quantized TFLite interpreter via ai-edge-litert, tflite-runtime, or TF."""
    global _cached_tflite_interpreter
    if _cached_tflite_interpreter is not None:
        return _cached_tflite_interpreter
    if not TFLITE_PATH.exists() or LiteInterpreter is None:
        return None
    interpreter = LiteInterpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    _cached_tflite_interpreter = interpreter
    return _cached_tflite_interpreter


def invalidate_model_cache() -> None:
    """Clear cached model artifacts (useful in tests or after retraining)."""
    global _cached_keras_model, _cached_tflite_interpreter, _cached_classes, _cached_metadata
    _cached_keras_model = None
    _cached_tflite_interpreter = None
    _cached_classes = None
    _cached_metadata = None


def get_model_summary_info() -> Dict[str, Any]:
    """Read model metadata without forcing a full model load on the home page."""
    if METADATA_PATH.exists() and CLASS_NAMES_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        return {
            "model_ready": MODEL_PATH.exists() or TFLITE_PATH.exists(),
            "tflite_ready": TFLITE_PATH.exists(),
            "num_classes": len(classes),
            "classes": [format_class_label(c) for c in classes],
            "raw_classes": classes,
            "metadata": meta,
        }
    return {
        "model_ready": False,
        "tflite_ready": False,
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


def cleanup_old_uploads(max_age_hours: int = UPLOAD_RETENTION_HOURS) -> int:
    """Remove orphaned upload files older than max_age_hours while preserving DB-referenced files."""
    if not UPLOAD_FOLDER.exists():
        return 0
    cutoff = time.time() - (max_age_hours * 3600)
    referenced = get_referenced_filenames()
    removed = 0
    for item in UPLOAD_FOLDER.iterdir():
        if not item.is_file() or item.name == ".gitkeep":
            continue
        if item.name in referenced:
            continue
        if item.stat().st_mtime < cutoff:
            item.unlink(missing_ok=True)
            removed += 1
    return removed


def _normalized_entropy(probs: np.ndarray) -> float:
    """Compute normalized Shannon entropy [0.0, 1.0] across predicted class probabilities."""
    n = len(probs)
    if n <= 1:
        return 0.0
    clipped = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    return entropy / math.log(n)


def _predict_probabilities(batch_array: np.ndarray) -> Tuple[np.ndarray, str]:
    """Run inference using TFLite (default when available) or Keras .h5."""
    use_tflite = INFERENCE_BACKEND in ("auto", "tflite") and TFLITE_PATH.exists()
    if use_tflite:
        interpreter = load_tflite_interpreter()
        if interpreter is not None:
            input_details = interpreter.get_input_details()[0]
            output_details = interpreter.get_output_details()[0]
            interpreter.set_tensor(input_details["index"], batch_array.astype(np.float32))
            interpreter.invoke()
            probs = interpreter.get_tensor(output_details["index"])[0]
            return probs, "tflite"

    keras_model = load_keras_model()
    if keras_model is None:
        raise RuntimeError(
            "Trained CNN model not found. Please run 'python download_dataset.py --all-classes' "
            "and 'python train_model.py' first."
        )
    probs = keras_model.predict(batch_array, verbose=0)[0]
    return probs, "keras"


def run_disease_prediction(
    image_path: Path,
    gradcam_path: Optional[Path] = None,
    remove_background: bool = False,
    lang: str = "en",
) -> Dict[str, Any]:
    """Validate, preprocess, classify an image, estimate severity %, and generate Grad-CAM."""
    class_names, metadata = _load_classes_and_meta()
    if not class_names or (not MODEL_PATH.exists() and not TFLITE_PATH.exists()):
        raise RuntimeError(
            "Trained CNN model not found. Please run 'python download_dataset.py --all-classes' "
            "and 'python train_model.py' first."
        )

    img_dim = int(metadata.get("img_size", 160))
    preprocess_mode = str(metadata.get("preprocess_mode", "mobilenet_v2"))

    batch_array, image_meta = validate_and_preprocess_image(
        image_path=image_path,
        img_size=(img_dim, img_dim),
        preprocess_mode=preprocess_mode,
        remove_background=remove_background,
    )

    probabilities, backend_used = _predict_probabilities(batch_array)
    sorted_indices = np.argsort(probabilities)[::-1]

    top_idx = int(sorted_indices[0])
    top_prob = float(probabilities[top_idx])
    top_class = class_names[top_idx]
    confidence_pct = round(top_prob * 100.0, 2)
    norm_entropy = _normalized_entropy(probabilities)
    leaf_likelihood = float(image_meta.get("leaf_likelihood", 1.0))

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

    leaf_warning = leaf_likelihood < LEAF_LIKELIHOOD_THRESHOLD
    is_uncertain = (
        (top_prob < CONFIDENCE_THRESHOLD)
        or (norm_entropy > ENTROPY_THRESHOLD)
        or leaf_warning
    )

    gradcam_generated = False
    if gradcam_path is not None and not leaf_warning:
        try:
            keras_model = load_keras_model()
            if keras_model is not None:
                generated = generate_gradcam_overlay(
                    model=keras_model,
                    batch_array=batch_array,
                    original_image_path=image_path,
                    output_path=gradcam_path,
                    class_index=top_idx,
                )
                gradcam_generated = generated is not None
        except Exception:
            gradcam_generated = False

    advisory = localize_advisory(get_disease_advisory(top_class), lang)

    return {
        "raw_label": top_class,
        "confidence": confidence_pct,
        "confidence_threshold": round(CONFIDENCE_THRESHOLD * 100.0, 0),
        "normalized_entropy": round(norm_entropy, 3),
        "leaf_likelihood": leaf_likelihood,
        "leaf_warning": leaf_warning,
        "is_uncertain": is_uncertain,
        "gradcam_generated": gradcam_generated,
        "inference_backend": backend_used,
        "top_predictions": top_predictions,
        "image_meta": image_meta,
        "advisory": advisory,
        "model_metadata": metadata,
    }


@app.route("/set-language/<lang_code>")
def set_language(lang_code: str):
    """Switch active UI language and return to referring page."""
    if lang_code in TRANSLATIONS:
        session["lang"] = lang_code
    next_url = request.referrer or url_for("home")
    return redirect(next_url)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    """Serve uploaded leaf images and Grad-CAM overlays from local or serverless /tmp storage."""
    return send_from_directory(str(UPLOAD_FOLDER), filename)


@app.route("/health")
def health():
    """Lightweight JSON healthcheck endpoint for Docker and cloud platforms."""
    model_ready = MODEL_PATH.exists() or TFLITE_PATH.exists()
    return jsonify(
        {
            "status": "ok" if model_ready else "degraded",
            "model_ready": model_ready,
            "tflite_ready": TFLITE_PATH.exists(),
        }
    ), (200 if model_ready else 503)


@app.route("/")
def home():
    """Render the agricultural home page."""
    model_info = get_model_summary_info()
    return render_template("index.html", model_info=model_info)


@app.route("/detect")
def detect():
    """Render the leaf image upload, camera capture, and preview page."""
    model_info = get_model_summary_info()
    samples = list_sample_images()
    return render_template("detect.html", model_info=model_info, samples=samples)


@app.route("/diseases")
def diseases():
    """Render the supported crops and disease advisory reference library."""
    lang = _active_lang()
    model_info = get_model_summary_info()
    raw_classes = model_info["raw_classes"]
    entries = []
    for raw_label in raw_classes:
        info = localize_advisory(get_disease_advisory(raw_label), lang)
        entries.append({"raw_label": raw_label, **info})
    return render_template("diseases.html", entries=entries, model_info=model_info)


@app.route("/predict", methods=["POST"])
@limiter.limit("30 per minute")
def predict():
    """Handle leaf image upload/camera/sample, run CNN + Grad-CAM + Weather, log to SQLite."""
    cleanup_old_uploads()
    lang = _active_lang()

    uploaded_file = request.files.get("leaf_image")
    sample_filename = (request.form.get("sample_filename") or "").strip()
    remove_bg = request.form.get("remove_background") == "on"
    city_name = (request.form.get("weather_city") or "").strip()
    lat_raw = (request.form.get("weather_lat") or "").strip()
    lon_raw = (request.form.get("weather_lon") or "").strip()

    saved_path: Optional[Path] = None
    saved_filename = ""
    source_name = ""

    if uploaded_file and uploaded_file.filename:
        original_name = secure_filename(uploaded_file.filename)
        if not is_allowed_filename(original_name):
            flash(
                "Unsupported file format. Please upload a JPG, JPEG, or PNG leaf image.",
                "danger",
            )
            return redirect(url_for("detect"))

        saved_filename = f"{uuid.uuid4().hex[:12]}_{original_name}"
        saved_path = UPLOAD_FOLDER / saved_filename
        uploaded_file.save(str(saved_path))
        source_name = original_name

    elif sample_filename:
        safe_sample = secure_filename(sample_filename)
        sample_src = SAMPLES_FOLDER / safe_sample
        if not sample_src.exists() or not is_allowed_filename(safe_sample):
            flash("Selected sample image was not found.", "danger")
            return redirect(url_for("detect"))

        saved_filename = f"sample_{uuid.uuid4().hex[:8]}_{safe_sample}"
        saved_path = UPLOAD_FOLDER / saved_filename
        shutil.copy2(sample_src, saved_path)
        source_name = safe_sample

    else:
        flash("Please select, capture, or drag-and-drop a leaf image before predicting.", "warning")
        return redirect(url_for("detect"))

    gradcam_filename = f"gradcam_{uuid.uuid4().hex[:10]}.png"
    gradcam_path = UPLOAD_FOLDER / gradcam_filename

    try:
        result = run_disease_prediction(
            saved_path,
            gradcam_path=gradcam_path,
            remove_background=remove_bg,
            lang=lang,
        )
    except ValueError as val_err:
        saved_path.unlink(missing_ok=True)
        gradcam_path.unlink(missing_ok=True)
        flash(str(val_err), "danger")
        return redirect(url_for("detect"))
    except RuntimeError as rt_err:
        flash(str(rt_err), "danger")
        return redirect(url_for("detect"))
    except Exception as exc:
        app.logger.exception("Unexpected prediction failure: %s", exc)
        saved_path.unlink(missing_ok=True)
        gradcam_path.unlink(missing_ok=True)
        flash(
            "An unexpected error occurred while analyzing the image. Please try another leaf photo.",
            "danger",
        )
        return redirect(url_for("detect"))

    actual_gradcam = gradcam_filename if result["gradcam_generated"] else ""
    adv = result["advisory"]

    # Optional Open-Meteo weather spray risk check
    weather_info = None
    if city_name or (lat_raw and lon_raw):
        try:
            lat_val = float(lat_raw) if lat_raw else None
            lon_val = float(lon_raw) if lon_raw else None
        except ValueError:
            lat_val, lon_val = None, None
        weather_info = fetch_weather_advisory(
            city_name=city_name,
            lat=lat_val,
            lon=lon_val,
            is_healthy=adv["is_healthy"],
            disease_name=result["raw_label"],
        )

    scan_id = save_scan(
        {
            "source_name": source_name,
            "image_filename": saved_filename,
            "gradcam_filename": actual_gradcam,
            "raw_label": result["raw_label"],
            "crop": adv["crop"],
            "disease_name": adv["disease_name"],
            "confidence": result["confidence"],
            "severity": adv["severity"],
            "is_healthy": adv["is_healthy"],
            "is_uncertain": result["is_uncertain"],
            "leaf_likelihood": result["leaf_likelihood"],
            "top_predictions": result["top_predictions"],
            "image_meta": result["image_meta"],
        }
    )

    if IS_VERCEL:
        ext = saved_path.suffix.lower().lstrip(".")
        mime = "image/png" if ext == "png" else "image/jpeg"
        b64_img = base64.b64encode(saved_path.read_bytes()).decode("ascii")
        image_url = f"data:{mime};base64,{b64_img}"
    else:
        image_url = url_for("uploaded_file", filename=saved_filename)

    gradcam_url = (
        url_for("uploaded_file", filename=actual_gradcam)
        if actual_gradcam
        else None
    )
    classes, _ = _load_classes_and_meta()
    class_choices = [
        {"raw": c, "label": format_class_label(c)} for c in classes
    ]

    return render_template(
        "result.html",
        image_url=image_url,
        gradcam_url=gradcam_url,
        scan_id=scan_id,
        scan_feedback=None,
        weather_info=weather_info,
        class_choices=class_choices,
        result=result,
    )


@app.route("/history")
def history():
    """Display past scan history and summary statistics."""
    scans = list_scans(limit=100)
    stats = get_scan_stats()
    return render_template("history.html", scans=scans, stats=stats)


@app.route("/history/<int:scan_id>")
def view_scan(scan_id: int):
    """Re-open a historical diagnosis on the Results dashboard."""
    scan = get_scan(scan_id)
    if not scan:
        flash("Scan record not found.", "warning")
        return redirect(url_for("history"))

    lang = _active_lang()
    advisory = localize_advisory(get_disease_advisory(scan["raw_label"]), lang)
    result = {
        "raw_label": scan["raw_label"],
        "confidence": scan["confidence"],
        "confidence_threshold": round(CONFIDENCE_THRESHOLD * 100.0, 0),
        "leaf_likelihood": scan["leaf_likelihood"],
        "leaf_warning": scan["leaf_likelihood"] < LEAF_LIKELIHOOD_THRESHOLD,
        "is_uncertain": scan["is_uncertain"],
        "inference_backend": "saved",
        "top_predictions": scan["top_predictions"],
        "image_meta": scan["image_meta"],
        "advisory": advisory,
    }
    image_url = url_for("uploaded_file", filename=scan["image_filename"])
    gradcam_url = (
        url_for("uploaded_file", filename=scan["gradcam_filename"])
        if scan.get("gradcam_filename")
        else None
    )
    classes, _ = _load_classes_and_meta()
    class_choices = [{"raw": c, "label": format_class_label(c)} for c in classes]

    return render_template(
        "result.html",
        image_url=image_url,
        gradcam_url=gradcam_url,
        scan_id=scan_id,
        scan_feedback={
            "accurate": scan.get("feedback_accurate"),
            "corrected_label": scan.get("corrected_label"),
        },
        weather_info=None,
        class_choices=class_choices,
        result=result,
    )


@app.route("/history/<int:scan_id>/feedback", methods=["POST"])
def submit_feedback(scan_id: int):
    """Record whether the farmer confirmed or corrected a scan diagnosis."""
    is_accurate = request.form.get("is_accurate") == "1"
    corrected_label = (request.form.get("corrected_label") or "").strip()
    updated = save_feedback(
        scan_id=scan_id,
        is_accurate=is_accurate,
        corrected_label="" if is_accurate else corrected_label,
    )
    if updated:
        flash("Thank you! Your feedback has been saved to improve future training.", "success")
    else:
        flash("Scan record not found.", "warning")
    return redirect(url_for("view_scan", scan_id=scan_id))


@app.route("/history/<int:scan_id>/delete", methods=["POST"])
def remove_scan(scan_id: int):
    """Delete a scan record and its associated image/heatmap files."""
    deleted = delete_scan(scan_id)
    if deleted:
        for fname in (deleted.get("image_filename"), deleted.get("gradcam_filename")):
            if fname:
                (UPLOAD_FOLDER / fname).unlink(missing_ok=True)
        flash("Scan record removed from history.", "success")
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
def clear_all_history():
    """Delete all scan records and clean up associated upload files."""
    deleted_rows = clear_scans()
    for row in deleted_rows:
        for fname in (row.get("image_filename"), row.get("gradcam_filename")):
            if fname:
                (UPLOAD_FOLDER / fname).unlink(missing_ok=True)
    flash("All scan history cleared.", "success")
    return redirect(url_for("history"))


@app.route("/report/<int:scan_id>/pdf")
def download_pdf(scan_id: int):
    """Generate and download a formatted Unicode PDF advisory report for a scan."""
    scan = get_scan(scan_id)
    if not scan:
        flash("Scan record not found for PDF generation.", "warning")
        return redirect(url_for("history"))

    lang = _active_lang()
    advisory = get_disease_advisory(scan["raw_label"])
    leaf_path = UPLOAD_FOLDER / scan["image_filename"] if scan.get("image_filename") else None
    gradcam_path = (
        UPLOAD_FOLDER / scan["gradcam_filename"]
        if scan.get("gradcam_filename")
        else None
    )

    pdf_bytes = build_advisory_pdf(
        scan=scan,
        advisory=advisory,
        leaf_image_path=leaf_path,
        gradcam_image_path=gradcam_path,
        lang=lang,
    )
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="CropGuard_Report_{scan_id}.pdf"'
        },
    )


@app.route("/api/predict", methods=["POST"])
@csrf.exempt
@limiter.limit("30 per minute")
def api_predict():
    """JSON prediction endpoint for programmatic testing and integration."""
    cleanup_old_uploads()

    uploaded_file = request.files.get("leaf_image")
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({"error": "No 'leaf_image' file provided."}), 400

    original_name = secure_filename(uploaded_file.filename)
    if not is_allowed_filename(original_name):
        return (
            jsonify({"error": "Unsupported file format. Allowed formats: JPG, JPEG, PNG."}),
            400,
        )

    remove_bg = request.form.get("remove_background") in ("1", "true", "on")
    unique_name = f"api_{uuid.uuid4().hex[:12]}_{original_name}"
    saved_path = UPLOAD_FOLDER / unique_name
    uploaded_file.save(str(saved_path))

    gradcam_name = f"api_gradcam_{uuid.uuid4().hex[:10]}.png"
    gradcam_path = UPLOAD_FOLDER / gradcam_name

    try:
        result = run_disease_prediction(
            saved_path,
            gradcam_path=gradcam_path,
            remove_background=remove_bg,
            lang=_active_lang(),
        )
    except ValueError as val_err:
        saved_path.unlink(missing_ok=True)
        gradcam_path.unlink(missing_ok=True)
        return jsonify({"error": str(val_err)}), 400
    except RuntimeError as rt_err:
        return jsonify({"error": str(rt_err)}), 503

    return jsonify(
        {
            "image_url": url_for("uploaded_file", filename=unique_name),
            "gradcam_url": (
                url_for("uploaded_file", filename=gradcam_name)
                if result["gradcam_generated"]
                else None
            ),
            **result,
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    """Handle oversized image uploads gracefully."""
    flash("The selected file exceeds the 8 MB limit. Please upload a smaller image.", "danger")
    return redirect(url_for("detect"))


@app.errorhandler(429)
def rate_limit_exceeded(_error):
    """Handle rate-limited requests cleanly for both UI and API."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Rate limit exceeded. Please wait a minute before retrying."}), 429
    flash("Too many requests in a short time. Please wait a minute and try again.", "warning")
    return redirect(url_for("detect"))


@app.errorhandler(404)
def page_not_found(_error):
    """Render clean 404 page."""
    return render_template("404.html"), 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
