export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/p03-liquor-law-rag
export PYTHONPATH := src
export FASTEMBED_CACHE_PATH ?= $(HOME)/.cache/p03-fastembed
export HF_HOME ?= $(HOME)/.cache/p03-hf
PY := uv run python
.PHONY: setup corpus gold eval docs serve test lint typecheck
setup:
	uv sync
corpus:  ## polite crawl of the guidance pages, parse, chunk at three sizes
	$(PY) -m liquorrag.fetch
	$(PY) -m liquorrag.corpus
gold:    ## rebuild eval/gold.jsonl (data answers recomputed independently from the P01 gold Parquet)
	$(PY) eval/make_gold.py
eval:    ## tune the gate on dev, evaluate on test, ablations -> results/*.json, figures/ablations.png (10-15 min on CPU)
	$(PY) -m liquorrag.run_eval
docs:
	$(PY) -m liquorrag.docs
serve:
	uv run uvicorn liquorrag.api:app --host 127.0.0.1 --port 8000
test:
	uv run pytest -q
lint:
	uv run ruff check src tests eval demo && uv run ruff format --check src tests eval demo
typecheck:
	uv run mypy src
