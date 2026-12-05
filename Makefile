.PHONY: install train serve test lint clean docker

install:
	python -m pip install -r requirements.txt

train:
	python -m src.train --cv-folds 5

serve:
	python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

test:
	python -m pytest

lint:
	python -m ruff check src tests scripts

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(pathlib.Path(p), ignore_errors=True) for p in ['artifacts', 'reports', '.pytest_cache', '.ruff_cache']]"

docker:
	docker compose up --build
