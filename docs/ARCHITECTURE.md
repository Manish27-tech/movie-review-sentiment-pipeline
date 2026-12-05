# Architecture

## Flow

```text
data/movie_reviews.csv
        │
        ▼
src/data.py ──► stratified train / holdout split
        │
        ▼
src/features.py
  clean_text()
  ├── word TF-IDF (1–2 grams, 30k max features)
  └── TextStatsTransformer (10 numeric features)
        │
        ▼
StandardScaler(with_mean=False)
        │
        ▼
src/models.py
  logistic regression
  complement naive Bayes
  SGD log-loss
  multinomial naive Bayes
        │
        ▼
5-fold stratified CV ──► best macro-F1 model
        │
        ├── src/evaluate.py  metrics + figures
        ├── src/explain.py   global and per-review terms
        └── artifacts/model.joblib
                 │
                 ▼
        src/predict.py ──► src/api.py ──► web demo
```

## Design choices

**Hybrid sparse/dense features.** Word n-grams capture phrases such as `not good`, while ten handcrafted features expose review length, emphasis and a small sentiment lexicon. The union is hstacked and consumed by linear or probabilistic classifiers. The default feature set is intentionally compact so CPU training stays fast and reproducible.

**Classical models.** The dataset is small and balanced. Linear models are fast, interpretable and strong baselines. Logistic regression is typically selected by macro F1; naive Bayes and SGD provide useful comparisons. No GPU or transformer download is required.

**Single fitted pipeline.** Cleaning is applied before the split, while vectorisation and classification are fitted only on the training split. This prevents vocabulary leakage from the holdout set. The API applies the same `clean_text` function before inference.

**Artifact contract.** `artifacts/model.joblib` stores the fitted pipeline plus metadata needed by the API: class names, threshold, metrics, examples and top global terms. The model is intentionally git-ignored.

## Boundaries

- `src/data.py` owns corpus access and splits.
- `src/features.py` owns text normalization and feature construction.
- `src/models.py` owns candidate definitions and CV.
- `src/evaluate.py` owns holdout metrics and static figures.
- `src/explain.py` owns coefficient/log-probability attribution.
- `src/train.py` orchestrates and writes artifacts.
- `src/predict.py` is the only inference layer used by the API and CLI.

## Extension points

Add a candidate in `build_models`, a feature block in `build_feature_union`, or an endpoint in `api.py`. Keep the artifact payload keys stable so `SentimentPredictor` remains compatible.
