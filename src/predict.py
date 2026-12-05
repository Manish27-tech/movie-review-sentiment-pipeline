"""Inference service for saved sentiment models."""

from __future__ import annotations

from pathlib import Path

import joblib

from .config import CLASS_NAMES, DEFAULT_THRESHOLD, MODEL_PATH
from .explain import top_text_terms
from .features import clean_text


class SentimentPredictor:
    def __init__(self, payload: dict, threshold: float = DEFAULT_THRESHOLD):
        self.model = payload["model"]
        self.best_model = payload.get("best_model", "unknown")
        self.metrics = payload.get("metrics", {})
        self.top_features = payload.get("top_features", [])
        self.examples = payload.get("examples", [])
        self.threshold = float(payload.get("threshold", threshold))
        self.class_names = payload.get("class_names", CLASS_NAMES)

    @classmethod
    def from_file(cls, path: str | Path = MODEL_PATH) -> "SentimentPredictor":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(model_path))

    def predict(self, texts: list[str], threshold: float | None = None) -> list[dict]:
        if not texts:
            return []
        cleaned = [clean_text(text) for text in texts]
        probabilities = self.model.predict_proba(cleaned)
        classes = [int(value) for value in self.model.classes_]
        positive_index = classes.index(1)
        cutoff = self.threshold if threshold is None else float(threshold)
        output = []
        for original, row in zip(texts, probabilities, strict=True):
            positive_probability = float(row[positive_index])
            label = 1 if positive_probability >= cutoff else 0
            confidence = positive_probability if label == 1 else 1.0 - positive_probability
            output.append(
                {
                    "label": label,
                    "sentiment": self.class_names.get(label, str(label)),
                    "confidence": round(confidence, 4),
                    "probabilities": {
                        "negative": round(1.0 - positive_probability, 4),
                        "positive": round(positive_probability, 4),
                    },
                    "threshold": round(cutoff, 2),
                    "top_terms": top_text_terms(self.model, original),
                }
            )
        return output

    def predict_one(self, text: str, threshold: float | None = None) -> dict:
        return self.predict([text], threshold=threshold)[0]

    def info(self) -> dict:
        return {
            "best_model": self.best_model,
            "threshold": self.threshold,
            "metrics": self.metrics,
            "top_features": self.top_features,
            "examples": self.examples,
            "class_names": self.class_names,
        }


def load_predictor(path: str | Path = MODEL_PATH) -> SentimentPredictor:
    return SentimentPredictor.from_file(path)
