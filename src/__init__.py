"""Quarterly US Macroeconomic Forecasting Toolkit."""

from .data import FRED_SERIES, load_quarterly_dataset
from .evaluation import BacktestResult, run_expanding_backtest, summarize_backtest
from .models import (
    ARModel,
    BayesianVAR,
    ConditionalForecastResult,
    ForecastResult,
    IRFResult,
    OLSVAR,
    RandomWalkModel,
    select_var_lag_order,
)

__all__ = [
    "FRED_SERIES",
    "load_quarterly_dataset",
    "RandomWalkModel",
    "ARModel",
    "OLSVAR",
    "BayesianVAR",
    "ForecastResult",
    "IRFResult",
    "ConditionalForecastResult",
    "select_var_lag_order",
    "BacktestResult",
    "run_expanding_backtest",
    "summarize_backtest",
]
