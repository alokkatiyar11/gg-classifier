"""
Tests for src/model.py (Net + ModelService).

Short goal:
- Validate tensor shapes and basic prediction behavior.
- Avoid loading real .pt weights (portable across machines).

@author: Alok Katiyar
Seattle University, ARIN 5360
@version: 0.1.0+w26
"""

import io

import pytest
import torch
from PIL import Image
from src.model import ModelService, Net


def test_net_forward_shape():
    """Net forward should output (batch, 10) logits for CIFAR-10."""
    net = Net()
    x = torch.zeros((1, 3, 32, 32))
    y = net(x)
    assert tuple(y.shape) == (1, 10)


def test_preprocess_image_shape(monkeypatch):
    """preprocess_image should return a (1, 3, 32, 32) tensor batch."""
    monkeypatch.setattr(ModelService, "load_model", lambda self: None)
    svc = ModelService("dummy.pt")

    img = Image.new("RGB", (64, 64), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    x = svc.preprocess_image(buf.getvalue())
    assert tuple(x.shape) == (1, 3, 32, 32)


def test_predict_raises_when_model_none(monkeypatch):
    """predict should raise if no model is loaded."""
    monkeypatch.setattr(ModelService, "load_model", lambda self: None)
    svc = ModelService("dummy.pt")
    svc.model = None

    with pytest.raises(Exception, match="No model loaded"):
        svc.predict(b"fake")


def test_predict_returns_top5(monkeypatch):
    """predict should return (class, confidence, 5 predictions)."""
    monkeypatch.setattr(ModelService, "load_model", lambda self: None)
    svc = ModelService("dummy.pt")

    class DummyModel:
        """Returns fixed logits so top-5 is deterministic."""

        def __call__(self, _x):
            return torch.tensor([[0.0, 0.1, 0.2, 3.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]])

    svc.model = DummyModel()

    # Keep it fast/deterministic (skip PIL + transforms)
    monkeypatch.setattr(svc, "preprocess_image", lambda _b: torch.zeros((1, 3, 32, 32)))

    predicted_class, confidence, top5 = svc.predict(b"fake-bytes")

    assert isinstance(predicted_class, str)
    assert isinstance(confidence, float)
    assert 0.0 <= confidence <= 1.0
    assert len(top5) == 5
    assert all(isinstance(c, str) and isinstance(p, float) for c, p in top5)


def test_predict_raises_when_preprocess_fails(monkeypatch):
    monkeypatch.setattr(ModelService, "load_model", lambda self: None)
    svc = ModelService("dummy.pt")

    # model exists so it gets past the "No model loaded" guard
    svc.model = object()

    monkeypatch.setattr(
        svc, "preprocess_image", lambda _b: (_ for _ in ()).throw(ValueError("bad image"))
    )

    with pytest.raises(ValueError, match="bad image"):
        svc.predict(b"fake")
