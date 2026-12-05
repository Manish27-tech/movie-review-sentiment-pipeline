"""Pydantic request and response contracts for the sentiment API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000, description="Movie review text")
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class TermContribution(BaseModel):
    term: str
    weight: float


class PredictionResponse(BaseModel):
    label: int
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    threshold: float
    top_terms: list[TermContribution]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class ModelInfoResponse(BaseModel):
    best_model: str
    threshold: float
    metrics: dict
    top_features: list[dict]
    examples: list[dict]
    class_names: dict
