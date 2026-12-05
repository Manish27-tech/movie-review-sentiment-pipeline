"""Shared fixtures for the sentiment test suite."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.data import load_movie_reviews
from src.models import build_models


@pytest.fixture(scope="session")
def dataset() -> tuple[pd.Series, pd.Series]:
    return load_movie_reviews()


@pytest.fixture(scope="session")
def sample(dataset) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    texts, target = dataset
    subset = texts.sample(n=600, random_state=7)
    subset_target = target.loc[subset.index]
    return train_test_split(
        subset, subset_target, test_size=200, stratify=subset_target, random_state=7
    )


@pytest.fixture(scope="session")
def trained_model(sample):
    x_train, _, y_train, _ = sample
    model = build_models()["logistic_regression"]
    return model.fit(x_train, y_train)


@pytest.fixture(scope="session")
def payload(trained_model, sample):
    _, x_test, _, y_test = sample
    return {
        "model": trained_model,
        "best_model": "logistic_regression",
        "class_names": {0: "negative", 1: "positive"},
        "metrics": {"accuracy": 0.8},
        "cv_scores": {},
        "threshold": 0.5,
        "top_features": [{"term": "great", "weight": 1.0, "direction": "positive"}],
        "examples": [{"text": "great movie", "label": 1, "sentiment": "positive"}],
        "trained_at": "test",
    }


@pytest.fixture()
def model_file(payload, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(payload, path)
    return path
