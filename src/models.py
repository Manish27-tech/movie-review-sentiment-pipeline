"""Sentiment classifier candidates and cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from .config import RANDOM_STATE
from .features import build_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=4.0,
                max_iter=2_000,
                class_weight="balanced",
                solver="liblinear",
                random_state=random_state,
            )
        ),
        "complement_nb": build_pipeline(ComplementNB(alpha=0.5)),
        "sgd_log_loss": build_pipeline(
            SGDClassifier(
                loss="log_loss",
                alpha=1e-4,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "multinomial_nb": build_pipeline(MultinomialNB(alpha=0.5)),
    }


def cross_validate_models(
    models: dict,
    texts,
    target,
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
    }
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, texts, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            key: round(float(np.mean(scores[f"test_{key}"])), 4) for key in scoring
        }
        results[name]["roc_auc_std"] = round(float(np.std(scores["test_roc_auc"])), 4)
        results[name]["fit_seconds"] = round(float(np.mean(scores["fit_time"])), 3)
    return results


def select_best_model(scores: dict[str, dict[str, float]], metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
