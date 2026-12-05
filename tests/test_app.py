"""
Automated test suite for Crop Disease Detection and Advisory System (Upgraded).
Tests:
- Image validation, foliage-likelihood heuristic, and Grad-CAM overlay
- Flask pages, i18n language switching, and error handling
- SQLite scan history CRUD & ReportLab PDF generation
- Real CNN predictions on held-out sample images
- Orphaned upload cleanup
"""

import io
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import MODEL_PATH, SAMPLES_FOLDER, UPLOAD_FOLDER, app, cleanup_old_uploads
from database import clear_scans, list_scans
from disease_info import get_disease_advisory
from image_utils import (
    estimate_leaf_likelihood,
    is_allowed_filename,
    validate_and_preprocess_image,
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    clear_scans()
    with app.test_client() as test_client:
        yield test_client
    # Clean up test scans & generated files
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


def test_leaf_likelihood_distinguishes_non_leaf():
    # Pure bright blue image has near-zero plant foliage likelihood
    blue_arr = np.zeros((160, 160, 3), dtype=np.uint8)
    blue_arr[:, :] = (30, 80, 230)
    assert estimate_leaf_likelihood(blue_arr) < 0.1

    # Leaf-green image has high foliage likelihood
    green_arr = np.zeros((160, 160, 3), dtype=np.uint8)
    green_arr[:, :] = (50, 160, 50)
    assert estimate_leaf_likelihood(green_arr) >= 0.9


def test_pages_and_i18n_switcher(client):
    for route in ["/", "/detect", "/diseases", "/history"]:
        resp = client.get(route)
        assert resp.status_code == 200

    resp_hi = client.get("/?lang=hi")
    assert resp_hi.status_code == 200
    assert "फसल रोग पहचान और सलाह प्रणाली".encode("utf-8") in resp_hi.data

    resp_te = client.get("/?lang=te")
    assert resp_te.status_code == 200
    assert "పంట వ్యాధి గుర్తింపు".encode("utf-8") in resp_te.data


def test_unsupported_extension_api(client):
    data = {"leaf_image": (io.BytesIO(b"hello"), "notes.txt")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    payload = resp.get_json()
    assert "Unsupported file format" in payload["error"]


def test_non_leaf_image_flags_uncertainty(client):
    if not MODEL_PATH.exists():
        pytest.skip("Trained model not present yet")

    # Blue-and-magenta synthetic pattern (clearly non-leaf)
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


def test_predict_history_gradcam_and_pdf(client):
    if not MODEL_PATH.exists():
        pytest.skip("Trained model not present yet")

    sample_files = sorted(SAMPLES_FOLDER.glob("*.jpg"))
    assert len(sample_files) > 0, "Expected sample images in static/samples/"

    sample_name = sample_files[0].name
    resp = client.post("/predict", data={"sample_filename": sample_name})
    assert resp.status_code == 200
    assert b"Diagnosis &amp; Advisory Report" in resp.data
    assert b"Grad-CAM" in resp.data

    scans = list_scans()
    assert len(scans) == 1
    scan_id = scans[0]["id"]
    assert scans[0]["gradcam_filename"]

    # Re-open historical scan
    resp_view = client.get(f"/history/{scan_id}")
    assert resp_view.status_code == 200

    # Download PDF report
    resp_pdf = client.get(f"/report/{scan_id}/pdf")
    assert resp_pdf.status_code == 200
    assert resp_pdf.mimetype == "application/pdf"
    assert resp_pdf.data.startswith(b"%PDF")

    # Delete scan
    resp_del = client.post(f"/history/{scan_id}/delete", follow_redirects=True)
    assert resp_del.status_code == 200
    assert len(list_scans()) == 0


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
