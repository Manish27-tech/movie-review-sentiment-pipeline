from __future__ import annotations

from src.models import build_models, cross_validate_models, select_best_model


def test_model_registry_contains_four_candidates():
    models = build_models()
    assert set(models) == {
        "logistic_regression",
        "complement_nb",
        "sgd_log_loss",
        "multinomial_nb",
    }


def test_cross_validation_and_selection(sample):
    x_train, _, y_train, _ = sample
    scores = cross_validate_models(build_models(), x_train, y_train, cv_folds=2)
    assert set(scores) == set(build_models())
    assert all("macro_f1" in values for values in scores.values())
    assert select_best_model(scores) in scores


def test_select_best_model_rejects_empty_scores():
    try:
        select_best_model({})
    except ValueError as exc:
        assert "no cross-validation" in str(exc)
    else:
        raise AssertionError("expected ValueError")
