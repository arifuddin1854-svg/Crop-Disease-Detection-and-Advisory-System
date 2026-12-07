"""
Comprehensive automated test suite for Crop Disease Detection and Advisory System.
Tests:
- Image validation, foliage likelihood, infected leaf area %, and GrabCut background removal
- Grad-CAM overlay generation and TFLite inference backend
- Flask routes, PWA assets, multi-language UI & localized advisories
- Weather-aware spray risk advisory (mocked Open-Meteo API)
- SQLite scan history CRUD, farmer feedback loop, and Unicode PDF generation
- CSRF enforcement & orphaned upload cleanup
"""

import io
import os
import time

import numpy as np
import pytest
from PIL import Image

from app import (
    MODEL_PATH,
    SAMPLES_FOLDER,
    TFLITE_PATH,
    UPLOAD_FOLDER,
    app,
    cleanup_old_uploads,
)
from database import clear_scans, get_scan, list_scans
from disease_info import get_disease_advisory
from image_utils import (
    analyze_leaf_severity,
    estimate_leaf_likelihood,
    is_allowed_filename,
    segment_leaf_background,
    validate_and_preprocess_image,
)
from pdf_report import build_advisory_pdf
from weather_service import fetch_weather_advisory


@pytest.fixture
def client():
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    clear_scans()
    with app.test_client() as test_client:
        yield test_client
    for row in clear_scans():
        for fname in (row.get("image_filename"), row.get("gradcam_filename")):
            if fname:
                (UPLOAD_FOLDER / fname).unlink(missing_ok=True)


def test_allowed_filenames():
    assert is_allowed_filename("leaf.jpg") is True
    assert is_allowed_filename("leaf.JPEG") is True
    assert is_allowed_filename("leaf.png") is True
    assert is_allowed_filename("document.pdf") is False
    assert is_allowed_filename("noextension") is False


def test_blank_and_corrupt_images_rejected(tmp_path):
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (128, 128), color=(255, 255, 255)).save(blank_path)
    with pytest.raises(ValueError, match="blank or uniform"):
        validate_and_preprocess_image(blank_path)

    bad_path = tmp_path / "corrupt.jpg"
    bad_path.write_bytes(b"not-a-real-image")
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        validate_and_preprocess_image(bad_path)


def test_leaf_likelihood_severity_and_segmentation():
    blue_arr = np.zeros((160, 160, 3), dtype=np.uint8)
    blue_arr[:, :] = (30, 80, 230)
    assert estimate_leaf_likelihood(blue_arr) < 0.1

    # Leaf with 75% green and 25% brown-yellow lesion
    leaf_arr = np.zeros((160, 160, 3), dtype=np.uint8)
    leaf_arr[:120, :] = (50, 160, 50)
    leaf_arr[120:, :] = (165, 120, 30)
    assert estimate_leaf_likelihood(leaf_arr) >= 0.9

    sev = analyze_leaf_severity(leaf_arr)
    assert 15.0 <= sev["infected_pct"] <= 35.0
    assert sev["severity_stage"] == "Moderate Spread (15-35%)"

    segmented = segment_leaf_background(leaf_arr)
    assert segmented.shape == leaf_arr.shape


def test_pillow_fallback_without_opencv(monkeypatch, tmp_path):
    monkeypatch.setattr("image_utils.cv2", None)
    leaf_arr = np.zeros((160, 160, 3), dtype=np.uint8)
    leaf_arr[:120, :] = (50, 160, 50)
    leaf_arr[120:, :] = (165, 120, 30)
    img_path = tmp_path / "leaf.jpg"
    Image.fromarray(leaf_arr).save(img_path)

    batch, meta = validate_and_preprocess_image(img_path, remove_background=True)
    assert batch.shape == (1, 160, 160, 3)
    assert meta["leaf_likelihood"] >= 0.9
    assert 15.0 <= meta["infected_pct"] <= 35.0


def test_pages_pwa_and_i18n(client):
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.get_json()["status"] == "ok"

    for route in [
        "/",
        "/detect",
        "/diseases",
        "/history",
        "/static/manifest.json",
        "/static/sw.js",
        "/static/icons/icon-192.png",
    ]:
        resp = client.get(route)
        assert resp.status_code == 200

    resp_hi = client.get("/?lang=hi")
    assert resp_hi.status_code == 200
    assert "फसल रोग पहचान और सलाह प्रणाली".encode("utf-8") in resp_hi.data

    resp_te = client.get("/?lang=te")
    assert resp_te.status_code == 200
    assert "పంట వ్యాధి గుర్తింపు".encode("utf-8") in resp_te.data


def test_csrf_enforced_for_html_post():
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = True
    with app.test_client() as csrf_client:
        resp = csrf_client.post("/predict", data={"sample_filename": "tomato_healthy.jpg"})
        assert resp.status_code == 400
    app.config["WTF_CSRF_ENABLED"] = False


def test_unsupported_extension_api(client):
    data = {"leaf_image": (io.BytesIO(b"hello"), "notes.txt")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "Unsupported file format" in resp.get_json()["error"]


def test_non_leaf_image_flags_uncertainty(client):
    if not (MODEL_PATH.exists() or TFLITE_PATH.exists()):
        pytest.skip("Trained model not present yet")

    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[:80, :] = (40, 60, 220)
    arr[80:, :] = (190, 40, 210)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/predict",
        data={"leaf_image": (buf, "non_leaf.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["leaf_warning"] is True
    assert payload["is_uncertain"] is True


def test_predict_tflite_gradcam_bg_removal_feedback_and_unicode_pdf(client):
    if not (MODEL_PATH.exists() or TFLITE_PATH.exists()):
        pytest.skip("Trained model not present yet")

    sample_files = sorted(SAMPLES_FOLDER.glob("*.jpg"))
    assert len(sample_files) > 0

    sample_name = sample_files[0].name
    resp = client.post(
        "/predict",
        data={"sample_filename": sample_name, "remove_background": "on"},
    )
    assert resp.status_code == 200
    assert b"Grad-CAM" in resp.data
    assert b"Estimated Symptomatic Leaf Area" in resp.data
    if TFLITE_PATH.exists():
        assert b"TFLITE" in resp.data

    scans = list_scans()
    assert len(scans) == 1
    scan_id = scans[0]["id"]
    assert scans[0]["gradcam_filename"]

    # Submit farmer feedback
    resp_fb = client.post(
        f"/history/{scan_id}/feedback",
        data={"is_accurate": "0", "corrected_label": "Tomato___Late_blight"},
        follow_redirects=True,
    )
    assert resp_fb.status_code == 200
    updated_scan = get_scan(scan_id)
    assert updated_scan["feedback_accurate"] == 0
    assert updated_scan["corrected_label"] == "Tomato___Late_blight"

    # Verify Unicode PDF generation in English and Hindi
    resp_pdf_en = client.get(f"/report/{scan_id}/pdf")
    assert resp_pdf_en.status_code == 200
    assert resp_pdf_en.mimetype == "application/pdf"
    assert resp_pdf_en.data.startswith(b"%PDF")

    adv = get_disease_advisory(updated_scan["raw_label"])
    hi_pdf = build_advisory_pdf(updated_scan, adv, lang="hi")
    assert hi_pdf.startswith(b"%PDF")

    # Delete scan
    resp_del = client.post(f"/history/{scan_id}/delete", follow_redirects=True)
    assert resp_del.status_code == 200
    assert len(list_scans()) == 0


def test_weather_advisory_with_mock(monkeypatch):
    class MockResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def mock_get(url, params=None, timeout=4.0):
        if "geocoding" in url:
            return MockResp(
                {
                    "results": [
                        {
                            "latitude": 17.385,
                            "longitude": 78.486,
                            "name": "Hyderabad",
                            "admin1": "Telangana",
                            "country": "India",
                        }
                    ]
                }
            )
        return MockResp(
            {
                "current": {
                    "temperature_2m": 26.5,
                    "relative_humidity_2m": 84,
                    "precipitation": 0.0,
                },
                "hourly": {
                    "precipitation_probability": [70] * 24,
                    "relative_humidity_2m": [85] * 24,
                },
            }
        )

    monkeypatch.setattr("weather_service.requests.get", mock_get)
    weather = fetch_weather_advisory(
        city_name="Hyderabad", is_healthy=False, disease_name="Tomato___Late_blight"
    )
    assert weather is not None
    assert "Hyderabad" in weather["location_label"]
    assert weather["spray_level"] == "warning"
    assert "High" in weather["spread_risk"]


def test_cleanup_old_uploads():
    orphan = UPLOAD_FOLDER / "test_orphan_temp.png"
    orphan.write_bytes(b"temp")
    old_time = time.time() - (48 * 3600)
    os.utime(orphan, (old_time, old_time))

    removed = cleanup_old_uploads(max_age_hours=24)
    assert removed >= 1
    assert not orphan.exists()


def test_advisory_fallback():
    adv = get_disease_advisory("Rice___Leaf_Blast")
    assert adv["crop"] == "Rice"
    assert not adv["is_healthy"]
    assert len(adv["preventive_measures"]) > 0
