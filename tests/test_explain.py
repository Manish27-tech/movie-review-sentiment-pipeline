from __future__ import annotations

from src.explain import save_top_features, save_top_features_plot, top_global_terms, top_text_terms


def test_global_terms_are_ranked(trained_model):
    terms = top_global_terms(trained_model, top_n=5)
    assert terms
    assert len(terms) <= 10
    assert all({"term", "weight", "direction"} <= set(item) for item in terms)


def test_text_terms_are_non_zero(trained_model):
    terms = top_text_terms(trained_model, "A wonderful and moving film with great acting.", top_n=5)
    assert terms
    assert all(item["weight"] != 0 for item in terms)
    assert len(terms) <= 5


def test_explain_artifacts_are_written(trained_model, tmp_path):
    terms = top_global_terms(trained_model, top_n=5)
    assert save_top_features(terms, tmp_path / "features.csv").exists()
    assert save_top_features_plot(terms, tmp_path / "features.png").exists()
