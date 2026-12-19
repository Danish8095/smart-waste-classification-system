"""
Basic API tests for the Waste Classification FastAPI backend.
"""

import io
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def make_test_image_bytes(fmt: str = "JPEG") -> bytes:
    img = Image.new("RGB", (300, 300), color=(120, 180, 90))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_check():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_index_serves_html():
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Waste Classifier" in resp.text


def test_predict_valid_image():
    with TestClient(app) as client:
        img_bytes = make_test_image_bytes("JPEG")
        resp = client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "predicted_class" in data
        assert 0.0 <= data["confidence"] <= 1.0
        assert isinstance(data["low_confidence"], bool)
        assert len(data["probabilities"]) == 6
        assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-4


def test_predict_rejects_non_image():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 400


def test_predict_rejects_oversized_file():
    with TestClient(app) as client:
        oversized = b"\x00" * (10 * 1024 * 1024 + 1)
        resp = client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized, "image/jpeg")},
        )
        assert resp.status_code == 413
