"""API tests. Skipped entirely when no model is present, so a fresh clone
without `scripts/get_model.py` having been run still reports honestly rather
than failing for the wrong reason."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_PATH, app

pytestmark = pytest.mark.skipif(
    not Path(MODEL_PATH).exists(), reason="no model available; run scripts/get_model.py"
)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def jpeg(width=640, height=480):
    img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def upload(content=None, name="test.jpg"):
    return {"file": (name, content if content is not None else jpeg(), "image/jpeg")}


def test_health_reports_model_loaded(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_model_info_lists_classes(client):
    body = client.get("/api/model").json()
    assert body["layout"] in ("end2end", "classic")
    assert isinstance(body["classes"], list) and body["classes"]


def test_detect_returns_the_expected_envelope(client):
    body = client.post("/api/detect", files=upload()).json()
    assert body["image"] == {"width": 640, "height": 480}
    assert body["count"] == len(body["detections"])
    assert body["timing_ms"]["inference"] > 0


def test_detections_stay_inside_the_image(client):
    body = client.post("/api/detect", files=upload(jpeg(800, 600))).json()
    for det in body["detections"]:
        b = det["box"]
        assert 0 <= b["x1"] <= b["x2"] <= 800
        assert 0 <= b["y1"] <= b["y2"] <= 600


def test_raising_confidence_never_adds_detections(client):
    low = client.post("/api/detect?confidence=0.10", files=upload()).json()["count"]
    high = client.post("/api/detect?confidence=0.90", files=upload()).json()["count"]
    assert high <= low


def test_confidence_outside_zero_to_one_is_rejected(client):
    assert client.post("/api/detect?confidence=1.5", files=upload()).status_code == 422


def test_annotated_image_comes_back_as_jpeg(client):
    res = client.post("/api/detect/image", files=upload())
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"
    assert "X-Detection-Count" in res.headers
    # Decodable, and the same size as what went in.
    out = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (480, 640)


def test_non_image_upload_is_rejected(client):
    res = client.post("/api/detect", files=upload(b"this is not an image"))
    assert res.status_code == 400


def test_empty_upload_is_rejected(client):
    res = client.post("/api/detect", files=upload(b""))
    assert res.status_code == 400


def test_missing_file_is_rejected(client):
    assert client.post("/api/detect").status_code == 422


def test_index_page_is_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "<!DOCTYPE html>" in res.text
