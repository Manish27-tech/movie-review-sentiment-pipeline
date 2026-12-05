from __future__ import annotations

from src.evaluate import (
    evaluate_model,
    save_confusion_matrix,
    save_cv_comparison,
    save_pr_curve,
    save_roc_curve,
    save_threshold_analysis,
)


def test_evaluate_model_returns_complete_metrics(trained_model, sample):
    _, x_test, _, y_test = sample
    metrics = evaluate_model(trained_model, x_test, y_test)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["threshold_analysis"]) > 5
    assert {row["name"] for row in metrics["per_class"]} == {"negative", "positive"}


def test_report_artifacts_are_written(trained_model, sample, tmp_path):
    _, x_test, _, y_test = sample
    metrics = evaluate_model(trained_model, x_test, y_test)
    probabilities = trained_model.predict_proba(x_test)
    positive = [int(value) for value in trained_model.classes_].index(1)
    assert save_confusion_matrix(metrics["confusion_matrix"], tmp_path / "cm.png").exists()
    assert save_roc_curve(y_test, probabilities[:, positive], tmp_path / "roc.png").exists()
    assert save_pr_curve(y_test, probabilities[:, positive], tmp_path / "pr.png").exists()
    assert save_cv_comparison(
        {"a": {"accuracy": 0.8, "macro_f1": 0.7, "roc_auc": 0.9}},
        tmp_path / "cv.png",
    ).exists()
    assert save_threshold_analysis(metrics["threshold_analysis"], tmp_path / "thresholds.csv").exists()
