#!/bin/sh
# Full reproduction (~10 min, 1 CPU). Deterministic seeds.
set -e
python scripts/01_make_dataset.py
python scripts/03_train_eval.py     # comparison, tuning, ablation, final model -> models/matcher.joblib
python scripts/02_eda.py            # EDA on DEV split only
python scripts/04_stress_tests.py
python scripts/05_error_analysis.py
python scripts/06_critical_thinking_experiments.py
python -m pytest -q tests
