"""FastAPI application for movie review sentiment inference."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_PATH, WEB_DIR
from .predict import load_predictor
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)


def create_app(model_path: str | Path = MODEL_PATH) -> FastAPI:
    app = FastAPI(
        title="Movie Review Sentiment API",
        description="Classical NLP sentiment analysis with TF-IDF, text statistics and linear models.",
        version="1.0.0",
    )
    predictor = load_predictor(model_path)
    app.state.predictor = predictor

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": predictor.best_model}

    @app.get("/api/classes")
    def classes() -> dict:
        return {"classes": predictor.class_names}

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": predictor.examples}

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> dict:
        return predictor.info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> dict:
        return predictor.predict_one(request.text, threshold=request.threshold)

    @app.post("/api/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(request: BatchPredictionRequest) -> dict:
        predictions = predictor.predict(request.texts, threshold=request.threshold)
        return {"predictions": predictions, "count": len(predictions)}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


try:
    app = create_app()
except FileNotFoundError as exc:  # pragma: no cover - startup message for fresh clones
    startup_error = str(exc)
    app = FastAPI(title="Movie Review Sentiment API (untrained)")
    app.state.startup_error = startup_error

    @app.get("/api/health")
    def missing_model() -> dict:
        raise HTTPException(status_code=503, detail=startup_error)
