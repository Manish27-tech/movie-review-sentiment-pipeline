# Deployment

## Local

```bash
python -m pip install -r requirements.txt
python -m src.train --cv-folds 5
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

## Docker

```bash
docker compose up --build
```

The image installs dependencies, trains a model with 3-fold CV at build time, and starts Uvicorn on port 8000. `docker-entrypoint.sh` trains on first start if the artifact is absent.

Health check:

```bash
curl -fsS http://127.0.0.1:8000/api/health
```

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_PORT` | `8000` | Container port used by the entrypoint |
| `CV_FOLDS` | `3` | CV folds used by first-start training |
| `MODEL_PATH` | `artifacts/model.joblib` | Optional model location for custom launchers |

The committed `.env.example` documents local values. The API itself does not require secrets.

## Production checklist

- Build the artifact in CI or a dedicated training job, not on every web replica.
- Pin dependency versions and retain the training data version.
- Put the service behind TLS and a reverse proxy.
- Add request-size limits and rate limiting at the edge.
- Monitor latency, error rate, prediction distribution and drift.
- Retrain on a representative, consented corpus before using a new domain.
- Keep a human in the loop for any consequential decision.

## Scaling

The model is CPU-only and fits comfortably in a small container. Scale horizontally with stateless replicas sharing a model artifact. For high throughput, batch requests and cache repeated texts at the application edge.

## Rollback

Keep the previous `model.joblib` and metadata. To roll back, restore the prior artifact and restart the service. Because the artifact is git-ignored, store it in an external artifact registry with a version tag.
