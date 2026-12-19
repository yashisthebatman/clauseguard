.PHONY: up down install ingest serve test lint eval eval-ablations gate clean fetch-official

install:
	pip install -e ".[dev,pdf]"

up:
	docker compose up -d --build

down:
	docker compose down

fetch-official:
	python scripts/fetch_official.py

ingest:
	python -m clauseguard.ingestion.indexer --data-dir data/raw

serve:
	uvicorn clauseguard.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	python -m pytest tests -q

lint:
	ruff check src tests eval
	mypy src --ignore-missing-imports

eval:
	python -m eval.rag_eval --ablations

eval-ablations:
	python -m eval.ablations

gate:
	python -m eval.gate

clean:
	rm -rf .pytest_cache src/*.egg-info build dist
