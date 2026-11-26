"""Expanding-window out-of-sample backtesting and forecast accuracy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .models import ForecastResult


@dataclass
class BacktestResult:
    """Stores every out-of-sample forecast record across origins, horizons, models, and variables."""

    records: pd.DataFrame
    horizons: Tuple[int, ...]
    models: List[str]
    variables: List[str]


def run_expanding_backtest(
    panel: pd.DataFrame,
    model_factories: Mapping[str, Callable[[], object]],
    start_origin: str = "2000-03-31",
    horizons: Sequence[int] = (1, 2, 4, 8),
    min_train_obs: int = 80,
    probabilistic_models: Iterable[str] = ("BVAR(4)",),
    n_draws: int = 400,
    seed: int = 42,
) -> BacktestResult:
    """Run a strictly causal expanding-window out-of-sample backtest.

    At each forecast origin t >= start_origin, every model is fitted strictly on
    panel.iloc[:t+1] and forecasts up to max(horizons) quarters ahead.
    """
    horizons_tuple = tuple(sorted(set(int(h) for h in horizons)))
    max_h = max(horizons_tuple)
    prob_set = set(probabilistic_models)
    n_total = len(panel)
    columns = list(panel.columns)

    start_ts = pd.Timestamp(start_origin)
    origin_indices = [
        i
        for i in range(min_train_obs - 1, n_total - min(horizons_tuple))
        if panel.index[i] >= start_ts
    ]
    if not origin_indices:
        raise ValueError("No valid forecast origins for the given panel and start_origin.")

    rows: List[Dict[str, object]] = []

    for step_idx, origin_i in enumerate(origin_indices):
        train_df = panel.iloc[: origin_i + 1]
        origin_date = panel.index[origin_i]
        # Only forecast as far ahead as we have actual realizations
        avail_h = min(max_h, n_total - 1 - origin_i)

        for model_name, factory in model_factories.items():
            model = factory()
            model.fit(train_df)
            draws_for_model = n_draws if model_name in prob_set else 50
            fc: ForecastResult = model.forecast(
                steps=avail_h,
                n_draws=draws_for_model,
                quantiles=(0.05, 0.16, 0.50, 0.84, 0.95),
                seed=seed + step_idx,
            )

            for h in horizons_tuple:
                if h > avail_h:
                    continue
                target_date = panel.index[origin_i + h]
                actual_row = panel.iloc[origin_i + h]
                pred_row = fc.mean.iloc[h - 1]
                q05 = fc.quantiles[0.05].iloc[h - 1]
                q16 = fc.quantiles[0.16].iloc[h - 1]
                q84 = fc.quantiles[0.84].iloc[h - 1]
                q95 = fc.quantiles[0.95].iloc[h - 1]

                for var in columns:
                    act = float(actual_row[var])
                    prd = float(pred_row[var])
                    err = prd - act
                    rows.append(
                        {
                            "origin_date": origin_date,
                            "target_date": target_date,
                            "horizon": h,
                            "model": model_name,
                            "variable": var,
                            "actual": act,
                            "forecast": prd,
                            "error": err,
                            "q05": float(q05[var]),
                            "q16": float(q16[var]),
                            "q84": float(q84[var]),
                            "q95": float(q95[var]),
                            "in_68": (float(q16[var]) <= act <= float(q84[var])),
                            "in_90": (float(q05[var]) <= act <= float(q95[var])),
                        }
                    )

    records_df = pd.DataFrame(rows)
    return BacktestResult(
        records=records_df,
        horizons=horizons_tuple,
        models=list(model_factories.keys()),
        variables=columns,
    )


def summarize_backtest(
    result: BacktestResult,
    baseline_model: str = "RandomWalk",
    exclude_covid: bool = False,
) -> pd.DataFrame:
    """Compute RMSE, MAE, Bias, and Relative RMSE vs. baseline by (variable, horizon, model).

    When `exclude_covid=True`, target quarters in calendar year 2020 are excluded so
    pandemic lockdowns do not dominate multi-decade forecast accuracy comparisons.
    """
    df = result.records.copy()
    if exclude_covid:
        df = df.loc[df["target_date"].dt.year != 2020]

    grouped = (
        df.groupby(["variable", "horizon", "model"], sort=False)
        .agg(
            n_eval=("error", "count"),
            rmse=("error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mae=("error", lambda s: float(np.mean(np.abs(s)))),
            bias=("error", "mean"),
            cov_68=("in_68", "mean"),
            cov_90=("in_90", "mean"),
        )
        .reset_index()
    )

    if baseline_model in grouped["model"].unique():
        base = grouped.loc[
            grouped["model"] == baseline_model, ["variable", "horizon", "rmse"]
        ].rename(columns={"rmse": "baseline_rmse"})
        grouped = grouped.merge(base, on=["variable", "horizon"], how="left")
        grouped["rel_rmse"] = grouped["rmse"] / grouped["baseline_rmse"]
        grouped = grouped.drop(columns=["baseline_rmse"])
    else:
        grouped["rel_rmse"] = np.nan

    return grouped


def pivot_rmse_table(
    summary_df: pd.DataFrame, metric: str = "rmse"
) -> pd.DataFrame:
    """Return a clean MultiIndex pivot table (variable, horizon) x model for display."""
    piv = summary_df.pivot(index=["variable", "horizon"], columns="model", values=metric)
    return piv
