# Poland Housing Price Prediction - Makefile
# ============================================
# Commands for development, training, and deployment

.PHONY: help install install-dev data train serve test lint format clean docker-build docker-run all

PYTHON := python
PIP := pip
PROJECT_NAME := poland-housing
MODEL_TYPE ?= lightgbm

# Default target
.DEFAULT_GOAL := help

# ============================================
# Help
# ============================================

help:  ## Show this help message
	@echo "Poland Housing Price Prediction"
	@echo "================================"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# ============================================
# Installation
# ============================================

install:  ## Install production dependencies
	$(PIP) install -e .

install-dev:  ## Install development dependencies
	$(PIP) install -e ".[dev]"
	pre-commit install || true

# ============================================
# Data
# ============================================

data:  ## Generate synthetic dataset
	@echo "Generating synthetic dataset..."
	$(PYTHON) -m poland_housing.data.generator 25000
	@echo "Dataset generated successfully!"

data-sample:  ## Generate small sample dataset (for CI)
	@echo "Generating sample dataset..."
	$(PYTHON) -m poland_housing.data.generator 500
	@echo "Sample dataset generated!"

# ============================================
# Training
# ============================================

train:  ## Train the model (use MODEL_TYPE=lightgbm|xgboost|random_forest|linear)
	@echo "Training $(MODEL_TYPE) model..."
	$(PYTHON) -m poland_housing.models.train --model-type $(MODEL_TYPE)
	@echo "Training complete!"

train-compare:  ## Compare all model types
	@echo "Comparing all models..."
	$(PYTHON) -m poland_housing.models.train --compare
	@echo "Comparison complete!"

train-quick:  ## Quick training on sample data (for testing)
	@echo "Quick training on sample..."
	$(PYTHON) -c "from poland_housing.data.loader import load_sample_data; \
		from poland_housing.models.train import train_model, save_model; \
		df = load_sample_data(); \
		pipeline, results = train_model(df, model_type='random_forest', track_with_mlflow=False); \
		save_model(pipeline); \
		print('Quick training complete!')"

# ============================================
# Serving
# ============================================

serve:  ## Start the FastAPI server
	@echo "Starting API server..."
	$(PYTHON) -m uvicorn poland_housing.api.app:app --host 0.0.0.0 --port 8000 --reload

serve-prod:  ## Start production server (no reload)
	$(PYTHON) -m uvicorn poland_housing.api.app:app --host 0.0.0.0 --port 8000

streamlit:  ## Start the Streamlit frontend
	@echo "Starting Streamlit app..."
	$(PYTHON) -m streamlit run src/poland_housing/api/streamlit_app.py --server.port 8501

# ============================================
# Testing & Quality
# ============================================

test:  ## Run all tests
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov:  ## Run tests with coverage
	$(PYTHON) -m pytest tests/ -v --cov=poland_housing --cov-report=term-missing --cov-report=html

test-unit:  ## Run unit tests only
	$(PYTHON) -m pytest tests/unit/ -v

test-integration:  ## Run integration tests only
	$(PYTHON) -m pytest tests/integration/ -v

lint:  ## Run linting
	$(PYTHON) -m ruff check src/ tests/
	$(PYTHON) -m ruff format --check src/ tests/

format:  ## Format code
	$(PYTHON) -m ruff check --fix src/ tests/
	$(PYTHON) -m ruff format src/ tests/

typecheck:  ## Run type checking
	$(PYTHON) -m mypy src/

# ============================================
# Docker
# ============================================

docker-build:  ## Build Docker image
	docker build -t $(PROJECT_NAME):latest .

docker-run:  ## Run Docker container
	docker run -p 8000:8000 $(PROJECT_NAME):latest

docker-shell:  ## Open shell in Docker container
	docker run -it --entrypoint /bin/bash $(PROJECT_NAME):latest

# ============================================
# MLflow
# ============================================

mlflow-ui:  ## Start MLflow UI
	mlflow ui --backend-store-uri mlruns --port 5000

# ============================================
# Cleanup
# ============================================

clean:  ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf mlruns/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

clean-data:  ## Remove generated data
	rm -rf data/raw/*.csv
	rm -rf data/processed/*.csv

clean-models:  ## Remove trained models
	rm -rf models/*.joblib
	rm -rf models/*.json

clean-all: clean clean-data clean-models  ## Clean everything

# ============================================
# Full Pipeline
# ============================================

all: install-dev data train test  ## Run full pipeline: install, generate data, train, test
	@echo "Full pipeline complete!"

ci: install-dev data-sample lint test  ## CI pipeline: install, sample data, lint, test
	@echo "CI pipeline complete!"
