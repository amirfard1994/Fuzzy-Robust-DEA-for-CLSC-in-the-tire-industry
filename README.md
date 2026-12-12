# DFR-CLSC: Data-driven fuzzy robust CLSC network redesign with capacity reconfiguration

Code, data and instances for the paper

> Fathollahi-Fard, A. M., & Dia, M. *Data-driven fuzzy robust closed-loop supply chain network redesign
> considering capacity reconfiguration strategies: an ALNS and fuzzy robust DEA framework for the North
> American tire industry.* (submitted to *Expert Systems with Applications*).

The framework has five stages:

| Stage | What it does | Code |
|---|---|---|
| 1 | Fuzzy possibilistic regression (FPR) + ANFIS forecast of market growth from public monthly data; fuzzy return/recovery rates from Ontario EPR records | `src/dfrclsc/forecasting.py`, `scripts/01_forecast.py` |
| 2 | 3 x 3 fuzzy demand-return scenarios | `src/dfrclsc/instance.py`, `scripts/02_build_instances.py` |
| 3 | Fuzzy robust MILP: keep/close/open, modular expansion, capacity reconfiguration (modes) | `src/dfrclsc/model.py` |
| 4 | Exact solution with HiGHS and a dual-guided ALNS | `src/dfrclsc/model.py`, `src/dfrclsc/alns.py`, `scripts/03-06` |
| 5 | Fuzzy & robust DEA (F&RDEA) ranking of redesign strategies | `src/dfrclsc/dea.py`, `scripts/07_frdea.py` |

## Installation
Python 3.10+ and the packages in `requirements.txt` (`pip install -r requirements.txt`). HiGHS is used through `highspy`; no commercial solver is needed.

## Reproducing the paper
```bash
./run_all.sh        # about 4-5 hours on a 2-core machine; every step can also be run separately
```
Tables are written to `results/tables/*.tex` and figures to `results/figures/`.

## Data (all public)
* `data/raw/fred_MRTSSM4413USN.csv` - U.S. Census Bureau, Retail sales: automotive parts, accessories and tire stores (FRED, monthly, NSA, Jan 1992-Sep 2026).
* `data/raw/fred_CUUR0000SETC.csv` - U.S. BLS, CPI-U motor vehicle parts and equipment (FRED); Oct 2025 is blank in the source and is interpolated.
* `data/raw/ontario_tire_observations.csv` - Ontario tire supply/collection/recovery records with their sources (OTS, RPRA).
* `data/raw/ontario_nodes.csv` - coordinates and 2021 Census populations of the 25 Ontario CMAs/CAs and the other network nodes.
* `data/processed/demand_growth_tfn.json` - fuzzy growth factor produced by Stage 1.

Facility capacities and unit costs that are not public are planning assumptions (see `src/dfrclsc/instance.py`, `ECON`, and Table 6 of the paper); the sensitivity analysis (`scripts/06_sensitivity.py`) shows their influence.

## Instances
`instances/ontario_2030.json` (case) and `instances/B{1..10}_s{1,2}.json` (synthetic benchmark; the seed-1 instances are reported in the paper, seed 2 of B3 and B6 is used for ALNS tuning only). Each JSON file contains sets, coordinates, distances, admissible arcs, capacities, costs, expansion modules, operating modes and the nine fuzzy scenarios (TFNs of demand per market, return rate and recovery yield).

## Main results files
* `results/case_strategies.csv`, `results/case_designs.json`, `results/case_kpis_by_scenario.csv`
* `results/bench_exact.csv`, `results/bench_exact_budget.csv`, `results/bench_alns.csv`, `results/alns_hist/`
* `results/sensitivity.csv`, `results/frdea_results.csv`, `results/frdea_rank_correlation.csv`

## Licence
MIT for code; data files keep the terms of their original publishers (FRED/BLS/Census are public domain; RPRA/OTS figures are cited).
