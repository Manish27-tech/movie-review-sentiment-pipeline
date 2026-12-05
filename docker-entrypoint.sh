#!/bin/sh
set -eu

if [ ! -f artifacts/model.joblib ]; then
  echo "No model artifact found; training a fresh model..."
  python -m src.train --cv-folds "${CV_FOLDS:-3}"
fi

exec uvicorn src.api:app --host 0.0.0.0 --port "${APP_PORT:-8000}"
