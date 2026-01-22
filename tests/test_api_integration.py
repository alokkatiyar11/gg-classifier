import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from src import main
from src.main import app
from src.model import ModelService

client = TestClient(app)


def test_predict_endpoint_structure(monkeypatch):
    # Patch model_service to avoid depending on your real .pt in CI/professor machine issues
    class DummyService:
        model = object()  # <-- IMPORTANT: passes getattr(...,"model",None) check

        def predict(self, _b):
            return (
                "cat",
                0.9,
                [
                    ("cat", 0.9),
                    ("dog", 0.05),
                    ("frog", 0.03),
                    ("ship", 0.01),
                    ("truck", 0.01),
                ],
            )

    monkeypatch.setattr(main, "model_service", DummyService())

    img = Image.new("RGB", (32, 32), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post("/predict", files={"file": ("t.png", buf, "image/png")})
    print(res.json())
    assert res.status_code == 200

    data = res.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert "top_5_predictions" in data
    assert len(data["top_5_predictions"]) == 5
    assert data["top_5_predictions"][0]["class_name"] == "cat"


# Model is not loaded due to wrong path
def test_load_model_raises_on_bad_path(monkeypatch):
    # Make torch.load fail
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("nope"))
    )

    svc = ModelService.__new__(ModelService)
    svc.model_path = "does-not-exist.pt"
    svc.device = "cpu"

    with pytest.raises(FileNotFoundError):
        svc.load_model()
