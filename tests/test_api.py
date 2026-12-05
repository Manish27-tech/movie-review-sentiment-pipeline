from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import create_app


def test_health_and_model_routes(model_file):
    client = TestClient(create_app(model_file))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    model = client.get("/api/model")
    assert model.status_code == 200
    assert model.json()["best_model"] == "logistic_regression"


def test_examples_and_classes_routes(model_file):
    client = TestClient(create_app(model_file))
    assert client.get("/api/examples").status_code == 200
    classes = client.get("/api/classes").json()["classes"]
    assert classes["1"] == "positive"


def test_single_and_batch_prediction(model_file):
    client = TestClient(create_app(model_file))
    response = client.post("/api/predict", json={"text": "A wonderful and moving film."})
    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"] in {"negative", "positive"}
    assert "top_terms" in body
    batch = client.post(
        "/api/predict/batch",
        json={"texts": ["great film", "awful film"], "threshold": 0.4},
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2


def test_validation_rejects_empty_text(model_file):
    client = TestClient(create_app(model_file))
    assert client.post("/api/predict", json={"text": ""}).status_code == 422
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422
