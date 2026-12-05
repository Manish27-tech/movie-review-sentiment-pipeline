# Testing

## Commands

```bash
python -m pytest
python -m ruff check src tests scripts
python scripts/check_project.py
python scripts/check_project.py --require-model
```

## Coverage map

| Area | Tests |
| --- | --- |
| Dataset loading, balance, split, round-trip | `tests/test_data.py` |
| Cleaning, stats, feature union, pipeline | `tests/test_features.py` |
| Candidate registry, CV, selection | `tests/test_models.py` |
| Holdout metrics and report files | `tests/test_evaluate.py` |
| Global and per-review explanations | `tests/test_explain.py` |
| Predictor, threshold, batch, artifact loading | `tests/test_predict.py` |
| FastAPI routes and validation | `tests/test_api.py` |
| End-to-end training smoke test | `tests/test_train.py` |

## Test design

The suite uses a 400-review session fixture for model tests and a 200-review subset for the training smoke test. It deliberately avoids a full 5-fold production run so CI stays fast while still exercising the real vectorisers, classifiers and artifact writer.

API tests build an app with a temporary model artifact; they do not depend on a repository-local `artifacts/model.joblib`.

## CI

`.github/workflows/ci.yml` runs on Python 3.11 for every push and pull request:

1. Install dependencies.
2. Run Ruff.
3. Run Pytest.
4. Verify the committed dataset and required files.

## Manual checks

```bash
python -m src.train --cv-folds 2
python -m src info
python -m src predict --text "The film is a joy from start to finish."
python -m uvicorn src.api:app --port 8000
```

Then open `http://127.0.0.1:8000` and try both example reviews and the threshold slider.
