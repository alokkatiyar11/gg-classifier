"""
FastAPI application for CNN image classification.
@author: Alok Katiyar
@email: akatiyar@seattleu.edu
@github: https://github.com/Alok
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid=190380
@version: 0.1.0+w26
"""

import logging
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import HTMLResponse, JSONResponse

from src.model import ModelService

# Path to trained model weights
MODEL_PATH = "src/model/gg_classifier.pt"  # change to "./model/gg_classifier.pt" if needed

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model service instance
model_service: ModelService | None = None


class PredictionResponse(BaseModel):
    """Response model for predictions."""

    predicted_class: str
    confidence: float
    top_5_predictions: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_loaded: bool
    message: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Load the model once at startup, and clean up on shutdown.
    """
    global model_service
    try:
        logger.info("Starting up: loading model...")
        model_service = ModelService(model_path=MODEL_PATH)
        logger.info("Model loaded successfully.")
    except Exception as e:
        model_service = None
        logger.exception("Failed to load model: %s", e)

    yield  # app runs here

    logger.info("Shutting down FastAPI app.")


app = FastAPI(title="Galactic Gadgets CNN Classifier", version="0.1.0", lifespan=lifespan)

# Optional CORS (helpful for local dev / browser calls)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    """
    Serve a tiny HTML page for uploading an image.
    (In the lab, you can also serve ./static/index.html; this is the simplest version.)
    """
    with open("static/index_new.html") as f:
        return f.read()


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """
    Health check endpoint.
    """
    loaded = model_service is not None and getattr(model_service, "model", None) is not None
    if loaded:
        return HealthResponse(status="healthy", model_loaded=True, message="Model is loaded.")
    return HealthResponse(
        status="degraded", model_loaded=False, message="Model is NOT loaded. Check logs."
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
    """
    Accept an uploaded image, run inference, return top-5 predictions.
    """
    global model_service

    if model_service is None or getattr(model_service, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(status_code=400, detail="Only PNG and JPEG images are supported")

    try:
        image_bytes = await file.read()
        predicted_class, confidence, top5 = model_service.predict(image_bytes)

        predicted_class = str(predicted_class)
        confidence = float(confidence)

        top_5_predictions = []
        for item in top5:
            class_name, prob = item[0], item[1]
            top_5_predictions.append(
                {
                    "class_name": str(class_name),
                    "probability": float(prob),
                }
            )

        return JSONResponse(
            content={
                "predicted_class": predicted_class,
                "confidence": confidence,
                "top_5_predictions": top_5_predictions,
            }
        )

    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise HTTPException(status_code=500, detail="Prediction failed") from e


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
