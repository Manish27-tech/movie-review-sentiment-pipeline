"""Regenerate the committed CSV from the NLTK movie review corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DATASET_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NLTK movie_reviews to CSV")
    parser.add_argument("--output", default=str(DATASET_PATH))
    args = parser.parse_args()

    import nltk
    from nltk.corpus import movie_reviews

    try:
        movie_reviews.fileids()
    except LookupError:
        nltk.download("movie_reviews", quiet=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for fileid in movie_reviews.fileids():
        rows.append(
            (
                Path(fileid).stem,
                movie_reviews.raw(fileid).replace("\r", " ").replace("\n", " ").strip(),
                1 if fileid.startswith("pos") else 0,
            )
        )
    rows.sort(key=lambda row: row[0])
    import csv

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", "text", "label"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} reviews to {output}")


if __name__ == "__main__":
    main()
