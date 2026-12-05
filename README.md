# Movie Review Sentiment Pipeline

An end-to-end classical NLP project for binary sentiment classification of movie reviews. The pipeline combines word TF-IDF features with handcrafted text statistics, compares four classifiers with stratified cross-validation, explains the selected model, and serves predictions through FastAPI with a browser UI.

## Highlights

- 2,000 real movie reviews (1,000 positive / 1,000 negative)
- Hybrid features: word 1–2 gram TF-IDF plus 10 text-statistic features
- Four candidates: logistic regression, complement naive Bayes, SGD log-loss, multinomial naive Bayes
- 5-fold stratified cross-validation with accuracy, macro F1 and ROC AUC
- Holdout evaluation with confusion matrix, ROC, precision-recall, calibration-oriented Brier score, log loss and threshold analysis
- Per-review term contributions and global coefficient inspection
- FastAPI endpoints for single and batch inference
- Browser demo with example reviews, adjustable threshold and top-term explanations
- Reference holdout: **0.8650 accuracy**, **0.8649 macro F1**, **0.9437 ROC AUC**
- Pytest suite, GitHub Actions CI, Docker image and reproducibility scripts

## Dataset

The repository includes `data/movie_reviews.csv`, a compact export of the NLTK `movie_reviews` corpus. Each row contains a review id, raw review text and a binary label (`1 = positive`, `0 = negative`).

```text
review_id,text,label
```

The corpus is a small, balanced benchmark intended for educational and portfolio use. See `docs/DATA_CARD.md` for provenance and limitations.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m src.train --cv-folds 5
python -m uvicorn src.api:app --reload
```

Open <http://127.0.0.1:8000> for the browser demo or <http://127.0.0.1:8000/docs> for the OpenAPI interface.

### CLI

```bash
python -m src train --cv-folds 5
python -m src info
python -m src predict --text "A warm, funny and beautifully acted story."
python -m src serve --reload
```

### Tests

```bash
python -m pytest
python -m ruff check src tests scripts
```

## API

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"The performances are wonderful and the ending is unforgettable.\"}"
```

Response shape:

```json
{
  "label": 1,
  "sentiment": "positive",
  "confidence": 0.94,
  "probabilities": {"negative": 0.06, "positive": 0.94},
  "threshold": 0.5,
  "top_terms": [{"term": "wonderful", "weight": 0.42}]
}
```

Endpoints: `GET /api/health`, `GET /api/classes`, `GET /api/examples`, `GET /api/model`, `POST /api/predict`, `POST /api/predict/batch`.

## Project layout

```text
src/        data loading, features, models, evaluation, explainability, API
tests/      unit and integration tests
scripts/    dataset export, full pipeline and project verification
web/        dependency-free browser demo
docs/       architecture, data card, model card, metrics, API and operations
data/       committed review corpus
artifacts/  generated model bundle (git-ignored)
reports/    generated metrics and figures (git-ignored)
```

## Reproducibility

The committed CSV makes model training deterministic apart from library-version differences. The default random seed is `42`. Generated artifacts are intentionally excluded from Git; run the training command after cloning.

To regenerate the CSV from NLTK:

```bash
python scripts/download_data.py
```

## Limitations

Sentiment is a coarse two-class signal. Sarcasm, mixed opinions, domain shift, demographic language variation and long-form plot summaries can produce errors. This is a benchmark and educational system, not a production moderation or recommendation decision engine.

## License

MIT. The NLTK movie review corpus retains its original dataset terms; see the data card.
