from __future__ import annotations

import pytest

from src.predict import SentimentPredictor, load_predictor


def test_predictor_scores_single_review(payload):
    predictor = SentimentPredictor(payload)
    result = predictor.predict_one("A wonderful, moving and beautifully acted film.")
    assert result["label"] in {0, 1}
    assert result["sentiment"] in {"negative", "positive"}
    assert 0 <= result["confidence"] <= 1
    assert 0 <= result["probabilities"]["positive"] <= 1
    assert result["top_terms"]


def test_threshold_changes_decision(payload):
    predictor = SentimentPredictor(payload)
    result = predictor.predict_one("A wonderful, moving and beautifully acted film.", threshold=0.99)
    assert result["label"] == 0
    assert result["threshold"] == 0.99


def test_batch_prediction_returns_matching_count(payload):
    predictor = SentimentPredictor(payload)
    results = predictor.predict(["great film", "terrible film", "fine film"])
    assert len(results) == 3
    assert predictor.predict([]) == []


def test_load_predictor_and_info(payload, model_file):
    predictor = load_predictor(model_file)
    info = predictor.info()
    assert info["best_model"] == "logistic_regression"
    assert info["examples"][0]["sentiment"] == "positive"


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "missing.joblib")
