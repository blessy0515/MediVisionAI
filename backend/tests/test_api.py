import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image


def _png(color=128, size=(80, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(trained_run, monkeypatch):
    monkeypatch.setenv("MEDIVISION_CHECKPOINT", str(trained_run / "simple_cnn" / "best.pt"))
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health_and_model(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "detail": None}
    info = client.get("/model").json()
    assert info["arch"] == "simple_cnn"
    assert info["classes"] == ["Normal", "Bacterial Pneumonia", "Viral Pneumonia"]


def test_predict(client, synth_data):
    path = next((synth_data / "test" / "PNEUMONIA").iterdir())
    r = client.post("/predict", files={"file": (path.name, path.read_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diagnosis"] in body["probabilities"]
    assert 0 <= body["confidence"] <= 100
    assert body["gradcam"].startswith("data:image/png;base64,")
    assert "disclaimer" in body


def test_predict_explain_and_no_cam(client):
    r = client.post("/predict?gradcam=false", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200 and r.json()["gradcam"] is None
    r = client.post("/predict?explain=Viral%20Pneumonia", files={"file": ("a.png", _png(), "image/png")})
    assert r.json()["gradcam_class"] == "Viral Pneumonia"
    r = client.post("/predict?explain=Cancer", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 422


def test_bad_uploads(client):
    assert client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("x.png", b"", "image/png")}).status_code == 400


def test_batch(client):
    files = [("files", (f"{i}.png", _png(40 * i), "image/png")) for i in range(3)]
    r = client.post("/predict/batch", files=files)
    assert r.status_code == 200 and [x["filename"] for x in r.json()] == ["0.png", "1.png", "2.png"]


def test_no_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIVISION_CHECKPOINT", str(tmp_path / "missing.pt"))
    from api.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", files={"file": ("a.png", _png(), "image/png")}).status_code == 503
