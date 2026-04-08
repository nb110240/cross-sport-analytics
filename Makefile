.PHONY: install data train dashboard test lint clean

install:
	pip install -e ".[dev]"
	pre-commit install

data:
	python -m src.data.nba_collector
	python -m src.data.soccer_collector

train:
	python -m src.models.impact_model
	python -m src.models.clustering
	python -m src.models.breakout_predictor

dashboard:
	streamlit run src/dashboard/app.py

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/
	black --check src/ tests/

format:
	ruff check --fix src/ tests/
	black src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
