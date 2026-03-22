.PHONY: install install-dev notebook train serve test lint clean data

# ── Setup ──────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pip install -e .

# ── Data ───────────────────────────────────────────────────────────────────
data:
	python data/generate_sample.py --n 50000 --output data/ids_sample_50k.csv
	@echo "✅  Dataset generated: data/ids_sample_50k.csv"

# ── Training ───────────────────────────────────────────────────────────────
train:
	python scripts/train.py \
	  --data data/ids_sample_50k.csv \
	  --model-dir models/ \
	  --epochs 50 \
	  --verbose
	@echo "✅  Models saved to models/"

# ── Notebook ───────────────────────────────────────────────────────────────
notebook:
	jupyter notebook notebooks/workshop_nids.ipynb

lab:
	jupyter lab

# ── API Server ─────────────────────────────────────────────────────────────
serve:
	uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

serve-prod:
	uvicorn src.serve:app --host 0.0.0.0 --port 8000 --workers 2

# ── Tests ──────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-fast:
	pytest tests/ -v -x

# ── Code quality ───────────────────────────────────────────────────────────
lint:
	ruff check src/ scripts/ tests/

format:
	black src/ scripts/ tests/

# ── Prediction ─────────────────────────────────────────────────────────────
predict:
	python scripts/predict.py \
	  --input data/ids_sample_50k.csv \
	  --output predictions.csv \
	  --model-dir models/

# ── Cleanup ────────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -f predictions.csv

clean-models:
	rm -f models/*.pkl models/*.pt models/*.npy
	@echo "Models cleared (re-run 'make train' to regenerate)"

# ── Help ───────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  Workshop NIDS — Available Commands"
	@echo "  ─────────────────────────────────────────"
	@echo "  make install      Install dependencies"
	@echo "  make data         Generate synthetic dataset"
	@echo "  make train        Train XGBoost + Autoencoder"
	@echo "  make notebook     Open workshop notebook"
	@echo "  make serve        Start FastAPI server (dev)"
	@echo "  make predict      Run batch prediction"
	@echo "  make test         Run test suite"
	@echo "  make clean        Remove cached files"
	@echo ""
