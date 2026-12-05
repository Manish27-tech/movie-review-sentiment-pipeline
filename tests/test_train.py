from __future__ import annotations

import json

import pandas as pd

from src.train import train_pipeline


def test_training_pipeline_writes_artifact_and_reports(sample, tmp_path):
    x_train, x_test, y_train, y_test = sample
    texts = pd.concat([x_train.head(150), x_test.head(50)]).reset_index(drop=True)
    target = pd.concat([y_train.head(150), y_test.head(50)]).reset_index(drop=True)
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    payload = train_pipeline(
        texts=texts,
        target=target,
        test_size=0.2,
        cv_folds=2,
        artifacts_dir=artifacts,
        reports_dir=reports,
    )
    assert (artifacts / "model.joblib").exists()
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model"] in payload["cv_scores"]
    assert (reports / "metrics.json").exists()
    assert (reports / "confusion_matrix.png").exists()
    assert (reports / "roc_curve.png").exists()
    assert payload["metrics"]["accuracy"] >= 0
