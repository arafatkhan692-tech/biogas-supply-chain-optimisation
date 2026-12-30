#!/usr/bin/env bash
# Run from a copy to retain previously archived numerical results.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
python src/s01_preprocess_eda.py
python src/s02_regression.py
python src/s03_deterministic.py
python src/s04_stochastic.py rp
python src/s04_stochastic.py ws
python src/s06_sensitivity.py
python src/s06b_checks.py
python src/s07_sampling.py
python src/s08_evaluate.py
python src/s09_reference.py
python src/s05_stochastic_figures.py
python src/s10_tables.py
python src/s11_yield_figure.py
