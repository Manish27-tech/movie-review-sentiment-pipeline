"""Lightweight repository readiness checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "requirements.txt",
    "src/train.py",
    "src/api.py",
    "web/index.html",
    "tests/test_api.py",
    "data/movie_reviews.csv",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check sentiment project readiness")
    parser.add_argument("--require-model", action="store_true")
    args = parser.parse_args()
    missing = [path for path in REQUIRED if not (ROOT / path).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    frame = pd.read_csv(ROOT / "data/movie_reviews.csv")
    assert list(frame.columns) == ["review_id", "text", "label"]
    assert frame["label"].nunique() == 2
    print(f"dataset rows={len(frame)} classes={frame['label'].value_counts().to_dict()}")
    model_path = ROOT / "artifacts" / "model.joblib"
    if args.require_model and not model_path.exists():
        raise SystemExit(f"missing model artifact: {model_path}")
    if model_path.exists():
        metadata = json.loads((ROOT / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
        print(f"model={metadata['best_model']} accuracy={metadata['metrics']['accuracy']}")
    print("project check passed")


if __name__ == "__main__":
    main()
