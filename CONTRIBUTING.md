# Contributing

Thank you for your interest in contributing to the NIDS Workshop prototype!

## Quick Setup

```bash
git clone https://github.com/lazybrain/workshop-nids-2026.git
cd workshop-nids-2026
pip install -r requirements-dev.txt
pip install -e .
```

## Running Tests

```bash
make test        # Full test suite with coverage
make test-fast   # Fast — stop on first failure
```

## Code Style

```bash
make format   # black
make lint     # ruff
```

## Project Structure

- `src/` — Core library (models, preprocessing, evaluation, API)
- `scripts/` — CLI tools (train, predict)
- `tests/` — Unit tests
- `notebooks/` — Workshop notebook
- `data/` — Dataset utilities

## Opening Issues

When reporting a bug, please include:
- Python version (`python --version`)
- OS
- The full error traceback
- Minimal reproducible example

## Contact

Dr. Zineb Hidila — EMSI / LPRI — DSIS Research Team  
GitHub: [@lazybrain](https://github.com/lazybrain)
