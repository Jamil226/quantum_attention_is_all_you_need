# Reproducible Verification Suite (`reproducible_code/`)

Self-contained CPU-only Python verification suite for the mathematical theorems, continuity moduli, sharpness witnesses, counterexamples, and classical softmax bridge accompanying the manuscript *Sharp Continuity Moduli and Sparse Retrieval Stability for Quantum Attention* (submitted to *Turkish Journal of Mathematics*).

## Environment Requirements

- Python 3.11+ (tested on Python 3.13.5, Apple Silicon CPU, < 8 GB RAM)
- Dependencies listed in `requirements.txt` (`numpy>=2.0`, `scipy>=1.13`, `sympy>=1.13`, `mpmath>=1.3`, `matplotlib>=3.9`, `pandas>=2.2`, `pytest>=8.0`)

## Quick Reproduction

From inside `reproducible_code/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 1. Run all automated theorem, modulus, counterexample, and bridge tests
pytest -v

# 2. Run all 8 reproducible numerical experiments and regenerate figures & summary tables
python run_all.py
```

## Outputs Generated

Running `pytest -v` and `python run_all.py` writes outputs locally under `reproducible_code/`:

- `results/raw/*.csv` — experiment tables (`exp01`–`exp08`)
- `results/processed/*.json` — fitted asymptotic slopes, deviations, and boundary checks
- `results/logs/execution_metadata.json` — interpreter/library versions, seed (`20261211`), and runtimes
- `results/logs/pytest_inequality_audit.csv` — automated LHS vs. RHS violation log
- `results/numerical_verification_summary.csv` — theorem-by-theorem summary table
- `figures/fig01..fig08.{pdf,png}` — publication-quality figures (600 dpi PNG + vector PDF)
