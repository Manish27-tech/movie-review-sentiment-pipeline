# API reference

Base URL: `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`.

## `GET /api/health`

```json
{"status": "ok", "model": "logistic_regression"}
```

Returns `503` if the application is imported without a trained artifact.

## `GET /api/classes`

```json
{"classes": {"0": "negative", "1": "positive"}}
```

## `GET /api/examples`

Returns two labelled holdout reviews for the UI. Example text is benchmark data, not user data.

## `GET /api/model`

Returns the selected model name, threshold, holdout metrics, top global terms, examples and class names.

## `POST /api/predict`

Request:

```json
{
  "text": "A warm, funny and beautifully acted story.",
  "threshold": 0.5
}
```

`text` is required (1–20,000 characters). `threshold` is optional and must be strictly between 0 and 1.

Response:

```json
{
  "label": 1,
  "sentiment": "positive",
  "confidence": 0.9312,
  "probabilities": {"negative": 0.0688, "positive": 0.9312},
  "threshold": 0.5,
  "top_terms": [
    {"term": "beautifully", "weight": 0.2841},
    {"term": "warm", "weight": 0.1932}
  ]
}
```

`confidence` is the probability of the selected class. `top_terms` contains the strongest signed contributions in the cleaned input.

## `POST /api/predict/batch`

```json
{
  "texts": ["great film", "a dull waste of time"],
  "threshold": 0.5
}
```

Accepts 1–50 texts and returns `{"predictions": [...], "count": 2}`.

## Errors

| Status | Meaning |
| --- | --- |
| `422` | Validation failure (empty text, too many texts, invalid threshold) |
| `503` | Model artifact missing |
| `500` | Unexpected inference error |

## Curl

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"A wonderful and moving film.\"}"
```

## Operational notes

The API loads one model bundle at startup and keeps it in process memory. For multiple workers, each worker loads its own copy. The model is CPU-only and small enough for a single container.
