#!/usr/bin/env bash
# Reproduces every result, table and figure of the paper (about 4-5 hours on a 2-core machine).
set -e
cd "$(dirname "$0")"
python3 data/raw/make_raw.py                 # raw public series (FRED) -> CSV
python3 scripts/01_forecast.py               # Stage 1: FPR + ANFIS, fuzzy growth factor
python3 scripts/02_build_instances.py        # Stage 2: fuzzy scenarios, case + synthetic instances
python3 scripts/03_case_study.py             # Stages 3-4: 18 redesign strategies, out-of-sample tests
python3 scripts/04_tuning.py                 # ALNS parameter tuning
python3 scripts/05_benchmark.py exact        # HiGHS (600 s limit), B1-B8 + case
python3 scripts/05_benchmark.py exact B9_s1 B10_s1
python3 scripts/05_benchmark.py exact_budget B9_s1 B10_s1
python3 scripts/05_benchmark.py alns B9_s1 B10_s1
python3 scripts/05_benchmark.py exact_budget # HiGHS with the ALNS time budget
python3 scripts/05_benchmark.py alns         # ALNS, 3 seeds
python3 scripts/06_sensitivity.py            # one-at-a-time sensitivity
python3 scripts/07_frdea.py cost             # Stage 5: F&RDEA (main specification)
python3 scripts/07_frdea.py kt               # F&RDEA (shortfall in kt; robustness check)
python3 scripts/08_report.py                 # LaTeX tables and figures
