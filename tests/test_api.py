"""Testes de contrato da API FastAPI e integridade do pipeline Grad-CAM."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.api import ModelBundle, app, set_model_bundle
from src.gradcam import GradCAM
from src.model import build_model, get_target_layer

TEST_CLASSES = ["Tomato___Early_blight", "Tomato___healthy", "Tomato___Late_blight"]


@pytest.fixture(autouse=True)
def mock_model_bundle():
    """Injeta um modelo ResNet18 leve em memória para testes independentes de disco."""
    model = build_model("resnet18", num_classes=len(TEST_CLASSES), pretrained=False)
    model.eval()
    bundle = ModelBundle(
        model=model,
        arch="resnet18",
        class_names=TEST_CLASSES,
        device=torch.device("cpu"),
    )
    set_model_bundle(bundle)
    yield bundle
    set_model_bundle(None)


def _make_png_bytes() -> bytes:
    arr = np.full((128, 128, 3), (60, 140, 60), dtype=np.uint8)
    arr[40:80, 40:80] = (180, 120, 40)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_home_returns_portuguese_ui() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Agro Grad-CAM" in resp.text
    assert "Escolher Imagem" in resp.text


def test_healthcheck_returns_ok() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["arch"] == "resnet18"
    assert payload["classes"] == TEST_CLASSES


def test_predict_returns_valid_json_and_gradcam_png() -> None:
    client = TestClient(app)
    png_bytes = _make_png_bytes()
    resp = client.post("/predict", files={"file": ("leaf.png", png_bytes, "image/png")})
    assert resp.status_code == 200

    data = resp.json()
    assert data["predicted_class"] in TEST_CLASSES
    assert 0.0 <= data["confidence"] <= 1.0
    assert set(data["probabilities"].keys()) == set(TEST_CLASSES)
    assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-3

    decoded = base64.b64decode(data["gradcam_overlay_base64"])
    with Image.open(io.BytesIO(decoded)) as img:
        assert img.size == (224, 224)


def test_predict_image_returns_png_and_headers() -> None:
    client = TestClient(app)
    png_bytes = _make_png_bytes()
    resp = client.post("/predict/image", files={"file": ("leaf.png", png_bytes, "image/png")})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.headers["x-predicted-class"] in TEST_CLASSES


def test_predict_rejects_invalid_image() -> None:
    client = TestClient(app)
    resp = client.post("/predict", files={"file": ("bad.txt", b"not-an-image", "text/plain")})
    assert resp.status_code == 400


def test_gradcam_removes_hooks_after_context() -> None:
    model = build_model("resnet18", num_classes=3, pretrained=False)
    target_layer = get_target_layer(model, "resnet18")
    with GradCAM(model, target_layer) as cam:
        assert len(cam._handles) == 2
        x = torch.randn(1, 3, 224, 224)
        heatmap, pred, conf = cam.generate(x)
        assert heatmap.shape == (224, 224)
        assert 0 <= pred < 3
        assert 0.0 <= conf <= 1.0
    assert len(cam._handles) == 0
