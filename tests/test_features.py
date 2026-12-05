from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import (
    STAT_NAMES,
    TextStatsTransformer,
    build_feature_union,
    build_pipeline,
    clean_text,
    feature_manifest,
)


def test_clean_text_normalizes_noise():
    text = "<b>Great</b> movie!!! Visit https://example.com NOW"
    cleaned = clean_text(text)
    assert "great" in cleaned
    assert "url" in cleaned
    assert "<b>" not in cleaned
    assert "https" not in cleaned
    assert "  " not in cleaned


def test_text_stats_transformer_outputs_named_features():
    transformer = TextStatsTransformer()
    values = transformer.transform(["not good but never boring!", "great wonderful film"])
    assert values.shape == (2, len(STAT_NAMES))
    assert np.isfinite(values).all()
    assert transformer.get_feature_names_out().tolist() == list(STAT_NAMES)


def test_feature_union_is_sparse_and_transformable():
    union = build_feature_union()
    texts = ["great movie with wonderful acting", "terrible movie with awful acting"] * 10
    matrix = union.fit_transform(texts)
    assert matrix.shape[0] == 20
    assert matrix.shape[1] > 10
    assert hasattr(matrix, "toarray")


def test_pipeline_fit_predict_proba():
    pipeline = build_pipeline(LogisticRegression())
    texts = ["great film", "terrible film", "wonderful acting", "awful plot"] * 3
    target = [1, 0, 1, 0] * 3
    pipeline.fit(texts, target)
    probabilities = pipeline.predict_proba(["great film"])
    assert probabilities.shape == (1, 2)
    assert 0 <= probabilities[0, 1] <= 1


def test_feature_manifest_lists_both_text_views():
    manifest = feature_manifest()
    assert manifest["word_ngrams"] == [1, 2]
    assert manifest["word_max_features"] == 30_000
    assert "positive_ratio" in manifest["text_stats"]
