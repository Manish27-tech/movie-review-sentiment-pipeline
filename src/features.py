"""Text cleaning, handcrafted statistics and sparse feature extraction."""

from __future__ import annotations

import html
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .config import WORD_MAX_FEATURES

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z']+")

NEGATIONS = {"not", "no", "never", "n't", "cannot", "without"}
POSITIVE_WORDS = {
    "amazing",
    "beautiful",
    "best",
    "brilliant",
    "charming",
    "delightful",
    "enjoyable",
    "excellent",
    "fantastic",
    "fun",
    "good",
    "great",
    "heartwarming",
    "impressive",
    "love",
    "loved",
    "moving",
    "perfect",
    "powerful",
    "recommend",
    "remarkable",
    "wonderful",
}
NEGATIVE_WORDS = {
    "awful",
    "bad",
    "boring",
    "dull",
    "disappointing",
    "hate",
    "hated",
    "horrible",
    "mess",
    "poor",
    "predictable",
    "ridiculous",
    "slow",
    "stupid",
    "terrible",
    "waste",
    "weak",
    "worst",
}
STAT_NAMES = [
    "char_count",
    "word_count",
    "avg_word_length",
    "exclamation_count",
    "question_count",
    "digit_count",
    "negation_count",
    "positive_hits",
    "negative_hits",
    "positive_ratio",
]


def clean_text(text: str) -> str:
    value = html.unescape(str(text))
    value = HTML_RE.sub(" ", value)
    value = URL_RE.sub(" url ", value)
    value = value.lower()
    value = re.sub(r"[^a-z0-9'!?.,\s]", " ", value)
    return SPACE_RE.sub(" ", value).strip()


class TextStatsTransformer(BaseEstimator, TransformerMixin):
    """Numeric style and lexicon features alongside sparse TF-IDF."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            words = WORD_RE.findall(str(text))
            word_count = len(words)
            char_count = len(str(text))
            positive = sum(word in POSITIVE_WORDS for word in words)
            negative = sum(word in NEGATIVE_WORDS for word in words)
            positive_ratio = positive / (positive + negative + 1)
            rows.append(
                [
                    char_count,
                    word_count,
                    (sum(len(word) for word in words) / word_count) if word_count else 0.0,
                    str(text).count("!"),
                    str(text).count("?"),
                    sum(character.isdigit() for character in str(text)),
                    sum(word in NEGATIONS for word in words),
                    positive,
                    negative,
                    positive_ratio,
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(STAT_NAMES, dtype=object)


def build_feature_union() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=WORD_MAX_FEATURES,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            ("stats", TextStatsTransformer()),
        ]
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", build_feature_union()),
            ("scale", StandardScaler(with_mean=False)),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "word_ngrams": [1, 2],
        "word_max_features": WORD_MAX_FEATURES,
        "text_stats": STAT_NAMES,
    }
