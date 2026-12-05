"""Load and split the movie review sentiment corpus."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, DATASET_PATH, RANDOM_STATE


def load_movie_reviews(path: str | Path | None = None) -> tuple[pd.Series, pd.Series]:
    dataset_path = Path(path or DATASET_PATH)
    if dataset_path.exists():
        frame = pd.read_csv(dataset_path)
    else:
        from nltk.corpus import movie_reviews

        rows = []
        for fileid in movie_reviews.fileids():
            rows.append(
                {
                    "review_id": Path(fileid).stem,
                    "text": movie_reviews.raw(fileid),
                    "label": 1 if fileid.startswith("pos") else 0,
                }
            )
        frame = pd.DataFrame(rows)
    frame = frame.dropna(subset=["text"]).copy()
    texts = frame["text"].astype(str).reset_index(drop=True)
    target = frame["label"].astype(int).reset_index(drop=True)
    return texts, target


def split_data(
    texts: pd.Series,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    return train_test_split(
        texts,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )


def dataset_summary(texts: pd.Series, target: pd.Series) -> dict:
    counts = target.value_counts().sort_index()
    return {
        "rows": len(texts),
        "classes": int(target.nunique()),
        "class_counts": [
            {
                "label": int(label),
                "name": CLASS_NAMES.get(int(label), str(label)),
                "rows": int(count),
            }
            for label, count in counts.items()
        ],
        "missing_text": int(texts.isna().sum()),
        "duplicate_text": int(texts.duplicated().sum()),
        "avg_characters": round(float(texts.str.len().mean()), 2),
        "avg_words": round(float(texts.str.split().str.len().mean()), 2),
    }


def save_dataset(texts: pd.Series, target: pd.Series, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"review_id": [f"review_{index:04d}" for index in range(len(texts))], "text": texts, "label": target})
    frame.to_csv(output, index=False)
    return output
