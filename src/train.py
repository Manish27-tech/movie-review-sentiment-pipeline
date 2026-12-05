"""Train, evaluate and export the sentiment pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DEFAULT_CV_FOLDS,
    DEFAULT_TEST_SIZE,
    DEFAULT_THRESHOLD,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_movie_reviews, split_data
from .evaluate import (
    evaluate_model,
    save_confusion_matrix,
    save_cv_comparison,
    save_pr_curve,
    save_roc_curve,
    save_threshold_analysis,
)
from .explain import save_top_features, save_top_features_plot, top_global_terms
from .features import clean_text, feature_manifest
from .models import build_models, cross_validate_models, select_best_model
from .utils import save_json, seed_everything, timer


def _examples(frame: pd.DataFrame) -> list[dict]:
    examples = []
    for label in [0, 1]:
        subset = frame[frame["label"] == label]
        if subset.empty:
            continue
        row = subset.iloc[0]
        examples.append(
            {
                "text": str(row["text"]),
                "label": int(label),
                "sentiment": CLASS_NAMES[int(label)],
            }
        )
    return examples


def train_pipeline(
    texts: pd.Series | None = None,
    target: pd.Series | None = None,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    threshold: float = DEFAULT_THRESHOLD,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    seed_everything(random_state)
    if texts is None or target is None:
        texts, target = load_movie_reviews()
    raw_summary = dataset_summary(texts, target)
    texts = texts.map(clean_text)
    x_train, x_test, y_train, y_test = split_data(
        texts, target, test_size=test_size, random_state=random_state
    )

    models = build_models(random_state=random_state)
    with timer("cross-validation"):
        cv_scores = cross_validate_models(
            models, x_train, y_train, cv_folds=cv_folds, random_state=random_state
        )
    best_name = select_best_model(cv_scores, metric="macro_f1")
    best_model = models[best_name]
    with timer("final fit"):
        best_model.fit(x_train, y_train)

    metrics = evaluate_model(best_model, x_test, y_test, threshold=threshold)
    top_terms = top_global_terms(best_model, top_n=20)
    examples = _examples(pd.DataFrame({"text": x_test.to_numpy(), "label": y_test.to_numpy()}))
    trained_at = datetime.now(timezone.utc).isoformat()

    artifacts = Path(artifacts_dir)
    reports = Path(reports_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    save_json(cv_scores, reports / "cv_scores.json")
    save_json(metrics, reports / "metrics.json")
    save_json(raw_summary, reports / "dataset_summary.json")
    save_json(feature_manifest(), reports / "feature_manifest.json")
    save_threshold_analysis(metrics["threshold_analysis"], reports / "threshold_analysis.csv")
    save_confusion_matrix(metrics["confusion_matrix"], reports / "confusion_matrix.png")
    probabilities = best_model.predict_proba(x_test)
    positive_index = [int(value) for value in best_model.classes_].index(1)
    save_roc_curve(y_test, probabilities[:, positive_index], reports / "roc_curve.png")
    save_pr_curve(y_test, probabilities[:, positive_index], reports / "pr_curve.png")
    save_cv_comparison(cv_scores, reports / "cv_comparison.png")
    save_top_features(top_terms, reports / "top_features.csv")
    save_top_features_plot(top_terms, reports / "top_features.png")

    metadata = {
        "project": "movie-review-sentiment-pipeline",
        "task": "binary movie-review sentiment classification",
        "best_model": best_name,
        "trained_at": trained_at,
        "random_state": random_state,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "threshold": threshold,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_names": CLASS_NAMES,
        "dataset": raw_summary,
        "features": feature_manifest(),
        "cv_scores": cv_scores,
        "metrics": metrics,
        "top_features": top_terms,
        "examples": examples,
    }
    payload = {
        "model": best_model,
        "best_model": best_name,
        "class_names": CLASS_NAMES,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "threshold": threshold,
        "top_features": top_terms,
        "examples": examples,
        "trained_at": trained_at,
    }
    model_path = artifacts / "model.joblib"
    metadata_path = artifacts / "metadata.json"
    joblib.dump(payload, model_path)
    save_json(metadata, metadata_path)

    print(f"best model: {best_name}")
    print(f"holdout accuracy: {metrics['accuracy']:.4f}")
    print(f"holdout macro F1: {metrics['macro_f1']:.4f}")
    print(f"holdout ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"model: {model_path}")
    print(f"reports: {reports}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the movie review sentiment pipeline")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = parser.parse_args()
    train_pipeline(
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        threshold=args.threshold,
        random_state=args.random_state,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
