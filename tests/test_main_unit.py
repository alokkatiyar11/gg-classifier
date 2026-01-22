"""
Unit tests for src/main.py route functions (no TestClient).

Goal:
- Call route functions directly (home/health/predict)
- Mock file IO + model_service + UploadFile behavior
- Keep tests fast and deterministic

@author: Alok Katiyar
Seattle University, ARIN 5360
@version: 0.1.0+w26
"""

import builtins

import pytest
import src.main as main


@pytest.mark.asyncio
async def test_home_returns_html(monkeypatch):
    """home() should return HTML string from disk (mocked open)."""

    class DummyFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return "<html><body>Hello</body></html>"

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: DummyFile())

    html = await main.home()
    assert "Hello" in html


@pytest.mark.asyncio
async def test_health_when_model_loaded(monkeypatch):
    """health() should return healthy if model_service.model exists."""

    class DummyService:
        model = object()

    monkeypatch.setattr(main, "model_service", DummyService())

    res = await main.health()
    assert res.status == "healthy"
    assert res.model_loaded is True


@pytest.mark.asyncio
async def test_health_when_model_missing(monkeypatch):
    """health() should return degraded if model_service is None."""

    monkeypatch.setattr(main, "model_service", None)

    res = await main.health()
    assert res.status == "degraded"
    assert res.model_loaded is False


@pytest.mark.asyncio
async def test_predict_raises_503_when_model_not_loaded(monkeypatch):
    """predict() should raise HTTPException 503 if model isn't loaded."""

    monkeypatch.setattr(main, "model_service", None)

    class DummyUploadFile:
        content_type = "image/png"

        async def read(self):
            return b"123"

    with pytest.raises(main.HTTPException) as e:
        await main.predict(DummyUploadFile())

    assert e.value.status_code == 503
    assert e.value.detail == "Model not loaded"


@pytest.mark.asyncio
async def test_predict_rejects_bad_content_type(monkeypatch):
    """predict() should raise 400 for unsupported content types."""

    class DummyService:
        model = object()

        def predict(self, _b):
            return "cat", 0.9, [("cat", 0.9)] * 5

    monkeypatch.setattr(main, "model_service", DummyService())

    class DummyUploadFile:
        content_type = "text/plain"

        async def read(self):
            return b"123"

    with pytest.raises(main.HTTPException) as e:
        await main.predict(DummyUploadFile())

    assert e.value.status_code == 400
    assert "Only PNG and JPEG" in e.value.detail


@pytest.mark.asyncio
async def test_predict_success_returns_json(monkeypatch):
    """predict() should return JSONResponse with correct structure."""

    class DummyService:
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

    class DummyUploadFile:
        content_type = "image/png"

        async def read(self):
            return b"fake-image-bytes"

    resp = await main.predict(DummyUploadFile())
    assert resp.status_code == 200

    body = resp.body.decode("utf-8")
    assert "predicted_class" in body
    assert "confidence" in body
    assert "top_5_predictions" in body


@pytest.mark.asyncio
async def test_home_serves_html(monkeypatch):
    """home() should read and return the HTML file contents."""

    class DummyFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return "<html><body>OK</body></html>"

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: DummyFile())

    html = await main.home()
    assert "OK" in html
