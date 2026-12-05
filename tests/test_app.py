"""
Automated test suite for Crop Disease Detection and Advisory System.
Tests image preprocessing/validation, Flask routes, error handling,
and real CNN predictions on held-out sample images.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import app, MODEL_PATH, SAMPLES_FOLDER
from disease_info import get_disease_advisory
from image_utils import is_allowed_filename, validate_and_preprocess_image


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_allowed_filenames():
    assert is_allowed_filename("leaf.jpg") is True
    assert is_allowed_filename("leaf.JPEG") is True
    assert is_allowed_filename("leaf.png") is True
    assert is_allowed_filename("document.pdf") is False
    assert is_allowed_filename("noextension") is False


def test_blank_image_rejected(tmp_path):
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (128, 128), color=(255, 255, 255)).save(blank_path)
    with pytest.raises(ValueError, match="blank or uniform"):
        validate_and_preprocess_image(blank_path)


def test_corrupt_image_rejected(tmp_path):
    bad_path = tmp_path / "corrupt.jpg"
    bad_path.write_bytes(b"not-a-real-image")
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        validate_and_preprocess_image(bad_path)


def test_home_and_detect_pages(client):
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert b"Crop Disease Detection and Advisory System" in resp_home.data
    assert b"Detect Disease" in resp_home.data

    resp_detect = client.get("/detect")
    assert resp_detect.status_code == 200
    assert b"Upload Crop Leaf Image" in resp_detect.data

    resp_diseases = client.get("/diseases")
    assert resp_diseases.status_code == 200
    assert b"Crop Disease Guide" in resp_diseases.data


def test_unsupported_extension_api(client):
    data = {"leaf_image": (io.BytesIO(b"hello"), "notes.txt")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    payload = resp.get_json()
    assert "Unsupported file format" in payload["error"]


def test_non_leaf_noise_image_returns_honest_prediction(client):
    if not MODEL_PATH.exists():
        pytest.skip("Trained model not present yet")

    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/predict",
        data={"leaf_image": (buf, "random_noise.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert 0 <= payload["confidence"] <= 100
    assert "advisory" in payload


def test_sample_leaf_predictions(client):
    if not MODEL_PATH.exists():
        pytest.skip("Trained model not present yet")

    sample_files = list(SAMPLES_FOLDER.glob("*.jpg"))
    assert len(sample_files) > 0, "Expected sample images in static/samples/"

    for sample_path in sample_files[:4]:
        with sample_path.open("rb") as fh:
            resp = client.post(
                "/api/predict",
                data={"leaf_image": (fh, sample_path.name)},
                content_type="multipart/form-data",
            )
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["confidence"] > 0
        assert payload["advisory"]["disease_name"]
        assert len(payload["advisory"]["treatments"]) > 0


def test_advisory_fallback():
    adv = get_disease_advisory("Rice___Leaf_Blast")
    assert adv["crop"] == "Rice"
    assert not adv["is_healthy"]
    assert len(adv["preventive_measures"]) > 0
