# rl_portfolio_optimization

`rl_portfolio_optimization` is a professionally organized rebuild of the original course project on reinforcement learning for portfolio allocation. The original notebooks remain the source of truth for behavior, and this repo only refactors that work into a cleaner structure so it is easier to run, inspect, and extend.

## Goals

- preserve the exact training and analysis behavior from both original notebooks
- preserve the current market-regime and policy-analysis workflow
- move notebook code into organized modules and scripts without redesigning it
- keep notebooks as references and analysis surfaces, not the source of truth

## Project Overview

The project studies how PPO-style reinforcement learning can be used for dynamic portfolio allocation using:

- asset-level ETF features
- shared cross-sectional market features
- macroeconomic state variables
- post-training market-regime and policy-regime analysis

The repo preserves two separate notebook-derived workflows:

- `V1 Gaussian`
  This is the Gaussian PPO version from `exploringPPOwithRealData_V1.ipynb`. It uses the BIL residual allocation scheme and the later training/evaluation setup.

- `V0.5 Dirichlet`
  This is the Dirichlet PPO version from `exploringPPOwithRealData_V0.5_(with combined nn).ipynb`. It uses the long-only normalized weight environment and its original training/evaluation flow.

## Repository Layout

```text
rl_portfolio_optimization/
  .venv/                         # local virtual environment
  .cache/                        # runtime cache (matplotlib)
  data/
    raw/                         # copied source datasets
    derived/                     # derived artifacts like market_regime.csv
  docs/
    Machine Learning II Project Report.pdf
  notebooks/                     # original notebooks kept as references
  reports/                       # auto-generated run reports
  scripts/                       # runnable notebook-faithful workflows
  src/rl_portfolio_optimization/
    common/                      # shared helpers (loading, performance, reporting, runtime)
    notebook_v1_gaussian/        # faithful V1 workflow modules
    notebook_v0_5_dirichlet/     # faithful V0.5 workflow modules
  models/                        # saved model weights
  figures/                       # optional manual figure output
  tests/
```

## Core Modules

- `src/rl_portfolio_optimization/common/`: notebook-shared data loading and performance helpers
- `src/rl_portfolio_optimization/common/reporting.py`: writes a run report and saves generated outputs
- `src/rl_portfolio_optimization/common/runtime.py`: suppresses warning noise and configures local runtime caches
- `src/rl_portfolio_optimization/notebook_v1_gaussian/`: faithful refactor of `exploringPPOwithRealData_V1.ipynb`
- `src/rl_portfolio_optimization/notebook_v0_5_dirichlet/`: faithful refactor of `exploringPPOwithRealData_V0.5_(with combined nn).ipynb`
- `scripts/run_notebook_v1_gaussian.py`: runs the V1 notebook workflow as organized Python code
- `scripts/run_notebook_v0_5_dirichlet.py`: runs the V0.5 notebook workflow as organized Python code

## Data

The original datasets have been copied into this repo:

- `data/raw/macro_data.csv`
- `data/raw/sector_panel.parquet`
- `data/derived/market_regime.csv`

Reference notebooks from the original project are preserved in `notebooks/`.

## Report

The original course report is included here:

- [Machine Learning II Project Report.pdf](docs/Machine%20Learning%20II%20Project%20Report.pdf)

## Environment Setup

```bash
cd /Users/mihikaghaisas/Desktop/CMU/rl_portfolio_optimization
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[parquet]' torch scikit-learn hmmlearn
```

This creates an isolated local environment for the repo and installs:

- PyTorch for both notebook training paths
- `scikit-learn` and `hmmlearn` for regime analysis
- `pyarrow` for reading `sector_panel.parquet`

## How To Run

Always start from the repo root:

```bash
cd /Users/mihikaghaisas/Desktop/CMU/rl_portfolio_optimization
source .venv/bin/activate
```

### Run V1 Gaussian Workflow

```bash
PYTHONPATH=src python3 scripts/run_notebook_v1_gaussian.py
```

### Run V0.5 Dirichlet Workflow

```bash
PYTHONPATH=src python3 scripts/run_notebook_v0_5_dirichlet.py
```

## Makefile Shortcuts

From the repo root you can also use:

```bash
make venv
make install
make v1
make v05
```

These map to:

- `make venv`: create `.venv`
- `make install`: install the project and required dependencies
- `make v1`: run the V1 Gaussian workflow
- `make v05`: run the V0.5 Dirichlet workflow

## Generated Reports

Each run now creates a timestamped report directory automatically under `reports/`.

Example layout:

```text
reports/
  notebook_v1_gaussian/
    20260404_225500/
      report.md
      training_validation_reward.png
      test_cumulative_return.png
      mc_dashboard.png
      representative_paths.png
      performance_by_market_regime.png
      performance_by_policy_regime.png
      mc_metrics.csv
      complete_env_mc_average.csv
      market_regime.csv
      agent_regime.csv
```

The `report.md` file links the saved figures and records key outputs for that run.

## Warning Handling

The run scripts now suppress the common warning noise that was cluttering local runs:

- matplotlib cache warnings
- notebook-style generic Python warnings
- noisy Arrow SIMD configuration chatter where possible

They also create a writable local matplotlib cache under `.cache/matplotlib`.

## Notes

This rebuild is intended to preserve behavior, not redesign the research logic. The two notebook workflows remain separate because they differ materially in environment behavior, policy parameterization, training setup, and evaluation path.
