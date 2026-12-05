# FAQ

## Is this the same as the news-topic or spam projects?

No. This project classifies movie-review sentiment with word TF-IDF plus text statistics. It uses a different corpus, target, feature union, evaluation report and UI from the earlier topic-classification and spam-detection repositories.

## Why not a transformer?

The goal is a fast, reproducible classical NLP baseline that trains on CPU in seconds and has no model-download dependency. A transformer is a reasonable future comparison, not a requirement for an end-to-end pipeline.

## Why commit the dataset?

It makes CI and fresh clones deterministic and avoids a runtime NLTK download. The corpus is small enough to include. `scripts/download_data.py` can regenerate it from NLTK.

## Why is `artifacts/model.joblib` missing after clone?

Artifacts are git-ignored by design. Run `python -m src.train --cv-folds 5` once, then start the API.

## How do I change the decision threshold?

Use the slider in the UI, pass `threshold` to `/api/predict`, or call `python -m src.train --threshold 0.4`. The threshold is stored in the artifact and metadata.

## Why do top terms sometimes include `stats__` names?

The feature union includes ten numeric text-statistic features alongside word n-grams. When one of those signals is influential, the explanation shows its name (for example `stats__exclamation_count`). Word-level terms are usually easier to read.

## Can I use this for production moderation?

No. It is a benchmark with a small historical corpus and coarse labels. Use human oversight, domain validation and a proper safety review for any consequential application.

## How do I add a classifier?

Add an estimator to `build_models` in `src/models.py`, then run training. Cross-validation, selection, evaluation and explanation will include it automatically. Ensure it exposes `predict_proba` for the API.

## How do I report a bug?

Open an issue with the command, Python version, full traceback and, if possible, a minimal review text that reproduces the problem. Do not include private or sensitive text.
