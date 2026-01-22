"""
Branch-coverage tests for FastAPI routes in src/main.py.

Goal:
- Increase coverage of main.py by exercising success and error paths
  for the "/" and "/predict" endpoints.

@author: Alok Katiyar
Seattle University, ARIN 5360
@version: 0.1.0+w26
"""

import builtins

import src.main as main
from fastapi.testclient import TestClient

client = TestClient(main.app)


def test_predict_returns_503_when_model_missing(monkeypatch):
    """
    Verify /predict returns 503 when the model service is not loaded.

    This tests your production reliability behavior: if the model isn't
    ready, you should not crash; instead you return an explicit HTTP 503.
    """
    monkeypatch.setattr(main, "model_service", None)

    res = client.post("/predict", files={"file": ("t.png", b"x", "image/png")})
    assert res.status_code == 503
    assert res.json()["detail"] == "Model not loaded"


def test_predict_returns_500_on_predict_exception(monkeypatch):
    """
    Verify /predict returns 500 when model inference fails unexpectedly.

    This covers the exception-handling path in main.py. We simulate a model
    bug (predict throws runtime error) and verify that FastAPI returns a 500.
    """

    class DummyService:
        """A fake model service that throws an exception during predict()."""

        model = object()

        def predict(self, _b):
            raise RuntimeError("boom")

    monkeypatch.setattr(main, "model_service", DummyService())

    res = client.post("/predict", files={"file": ("t.png", b"x", "image/png")})
    assert res.status_code == 500
    assert res.json()["detail"] == "Prediction failed"


def test_home_serves_html(monkeypatch):
    """
    GET "/" should return an HTML page.

    In production the handler reads ./static/index.html from disk.
    To make this test portable (works on professor machine / CI), we monkeypatch
    the builtin open() call and return a fake HTML file object.
    """

    class DummyFile:
        """A lightweight file-like object that supports context manager usage."""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return "<html><body>ok</body></html>"

    # Patch builtin open(), because open() is not inside src.main namespace
    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: DummyFile())

    res = client.get("/")
    assert res.status_code == 200
    assert "ok" in res.text


def test_health_ok_when_model_loaded(monkeypatch):
    """
    Health endpoint should return model_loaded=True when model service is present.

    This covers the "healthy" branch in /health logic where the model is loaded.
    """

    class DummyService:
        """A minimal dummy service representing a loaded model."""

        model = object()

    monkeypatch.setattr(main, "model_service", DummyService())

    res = client.get("/health")
    assert res.status_code == 200

    data = res.json()
    assert data["model_loaded"] is True
    assert data["status"] in ("healthy", "ok")  # allow small implementation differences


def test_predict_success_structure(monkeypatch):
    """
    /predict should return 200 and a valid response JSON structure.

    This covers the "happy path" in predict endpoint:
    - reads bytes
    - calls model_service.predict()
    - builds top_5_predictions list of dicts
    - returns PredictionResponse JSON
    """

    class DummyService:
        """Dummy model service that returns deterministic inference output."""

        model = object()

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

    res = client.post("/predict", files={"file": ("t.png", b"123", "image/png")})
    assert res.status_code == 200

    body = res.json()

    # Basic schema checks
    assert body["predicted_class"] == "cat"
    assert "confidence" in body
    assert 0.0 <= body["confidence"] <= 1.0
    assert "top_5_predictions" in body
    assert len(body["top_5_predictions"]) == 5

    # Validate top-5 payload shape
    first = body["top_5_predictions"][0]
    assert "class_name" in first
    assert "probability" in first
