# Quarterly US Macroeconomic Forecasting Model

A Python and Jupyter Notebook toolkit for forecasting core US macroeconomic indicators (**Real GDP growth, Business CapEx growth, Core PCE inflation, Unemployment rate, Federal Funds rate, and the 10Y–Fed Funds term spread**) using historical data from **FRED (Federal Reserve Economic Data)**.

## Features
- **Automated FRED Ingestion & Local Caching** (`src/data.py`): Fetches `GDPC1`, `A008RL1Q225SBEA` (Real Nonresidential Fixed Investment / Business CapEx growth, 1947–present), `PCEPILFE`, `CPIAUCSL`, `UNRATE`, `FEDFUNDS`, `GS10`, and `USREC` directly via FRED public CSV endpoints (no API key required) and caches raw and processed quarterly panels locally.
- **Core Econometric Models** (`src/models.py`):
  - **Random Walk** (no-change benchmark)
  - **Univariate AR($p$)** benchmark
  - **OLS VAR($p$)** with common-sample AIC/BIC/HQIC lag selection
  - **Bayesian VAR (Minnesota Prior)** using the exact conjugate Normal-Inverse-Wishart dummy-observation formulation (Bańbura, Giannone & Reichlin 2010) with optional Lenza & Primiceri (2022)-style heteroskedastic downweighting of extreme 2020 COVID-19 outlier quarters.
- **Structural & Scenario Tools**:
  - Cholesky-identified **Impulse Response Functions (IRFs)** with 68% and 90% posterior credible bands.
  - Exact **Waggoner & Zha (1999) Conditional Forecasts** for monetary policy scenarios (*e.g., Higher-for-Longer vs. Rapid Easing*).
- **Expanding-Window Out-of-Sample Backtesting** (`src/evaluation.py`): Strictly causal multi-horizon (1Q, 2Q, 4Q, 8Q) evaluation with RMSE, MAE, relative RMSE vs. Random Walk, and 68%/90% interval coverage checks.

## Project Structure
```text
us-macro-forecast/
├── us_macro_forecast.ipynb   # Interactive analysis & forecasting notebook
├── src/
│   ├── data.py               # FRED downloader, caching, quarterly alignment
│   ├── models.py             # RandomWalk, AR(p), OLSVAR, BayesianVAR, IRFs, conditional forecasts
│   ├── evaluation.py         # Expanding-window backtesting & accuracy tables
│   └── plotting.py           # Matplotlib visualizations (history, backtests, fan charts, IRFs)
├── tests/
│   └── test_models.py        # Unit tests
├── data/                     # Cached FRED CSVs and quarterly_panel.csv
└── requirements.txt
```

## Quick Start
```bash
# Run unit tests
pytest

# Launch the Jupyter notebook
jupyter lab us_macro_forecast.ipynb
```
