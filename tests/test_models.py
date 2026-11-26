"""Unit tests for quarterly US macroeconomic forecasting toolkit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import annualized_qoq_pct, build_quarterly_panel
from src.evaluation import run_expanding_backtest, summarize_backtest
from src.models import (
    ARModel,
    BayesianVAR,
    OLSVAR,
    RandomWalkModel,
    ma_coefficients,
    max_eigenvalue_modulus,
    select_var_lag_order,
)


def _synthetic_macro_panel(n_quarters: int = 160, seed: int = 123) -> pd.DataFrame:
    """Generate a stationary 6-variable synthetic macro VAR(1) dataset for fast tests."""
    rng = np.random.default_rng(seed)
    cols = [
        "gdp_growth",
        "capex_growth",
        "core_pce_inflation",
        "unemployment",
        "fed_funds",
        "term_spread",
    ]
    k = len(cols)
    A1 = np.array(
        [
            [0.35, 0.08, -0.05, 0.05, -0.10, 0.25],
            [0.15, 0.45, -0.04, 0.03, -0.15, 0.20],
            [0.05, 0.02, 0.65, -0.08, -0.04, 0.02],
            [-0.08, -0.04, 0.02, 0.85, 0.04, -0.05],
            [0.10, 0.05, 0.12, -0.10, 0.80, 0.05],
            [-0.05, -0.02, -0.04, 0.08, -0.12, 0.72],
        ]
    )
    c = np.array([1.4, 2.2, 0.9, 0.8, 0.4, 0.3])
    cov = np.eye(k) * 0.25 + 0.03
    L = np.linalg.cholesky(cov)

    y = np.zeros((n_quarters + 40, k))
    y[0] = np.array([2.5, 5.0, 2.2, 5.0, 4.0, 1.2])
    for t in range(1, len(y)):
        y[t] = c + A1 @ y[t - 1] + L @ rng.standard_normal(k)

    idx = pd.date_range("1980-03-31", periods=n_quarters, freq="QE")
    return pd.DataFrame(y[40:], index=idx, columns=cols)


def test_annualized_qoq_pct_exact() -> None:
    idx = pd.date_range("2020-03-31", periods=3, freq="QE")
    s = pd.Series([100.0, 101.0, 102.01], index=idx)
    g = annualized_qoq_pct(s)
    expected = ((1.01**4) - 1.0) * 100.0
    assert np.isnan(g.iloc[0])
    assert np.isclose(g.iloc[1], expected, atol=1e-10)
    assert np.isclose(g.iloc[2], expected, atol=1e-10)


def test_build_quarterly_panel_alignment() -> None:
    q_idx = pd.date_range("2000-01-01", periods=12, freq="QS")
    m_idx = pd.date_range("2000-01-01", periods=36, freq="MS")
    raw = {
        "GDPC1": pd.Series(np.linspace(10000, 11000, 12), index=q_idx),
        "A008RL1Q225SBEA": pd.Series(np.full(12, 5.0), index=q_idx),
        "PCEPILFE": pd.Series(np.linspace(80, 85, 36), index=m_idx),
        "UNRATE": pd.Series(np.full(36, 4.5), index=m_idx),
        "FEDFUNDS": pd.Series(np.full(36, 3.0), index=m_idx),
        "GS10": pd.Series(np.full(36, 4.5), index=m_idx),
        "USREC": pd.Series(np.zeros(36), index=m_idx),
    }
    panel, rec, levels = build_quarterly_panel(raw, start_date="2000-01-01")
    assert len(panel) == 11  # first quarter lost to QoQ diff
    assert list(panel.columns) == [
        "gdp_growth",
        "capex_growth",
        "core_pce_inflation",
        "unemployment",
        "fed_funds",
        "term_spread",
    ]
    assert np.allclose(panel["term_spread"], 1.5)
    assert np.allclose(panel["capex_growth"], 5.0)
    assert len(rec) == len(panel)
    assert "GDPC1" in levels.columns
    assert "A008RL1Q225SBEA" in levels.columns


def test_build_quarterly_panel_handles_single_missing_interior_month() -> None:
    q_idx = pd.date_range("2025-01-01", periods=6, freq="QS")
    m_idx = pd.date_range("2025-01-01", periods=19, freq="MS")  # includes 1 trailing month in Q3 2026
    unrate = pd.Series(np.full(19, 4.3), index=m_idx).drop(pd.Timestamp("2025-10-01"))
    raw = {
        "GDPC1": pd.Series(np.linspace(24000, 24600, 6), index=q_idx),
        "A008RL1Q225SBEA": pd.Series(np.full(6, 6.0), index=q_idx),
        "PCEPILFE": pd.Series(np.linspace(125, 130, 19), index=m_idx),
        "UNRATE": unrate,
        "FEDFUNDS": pd.Series(np.full(19, 4.0), index=m_idx),
        "GS10": pd.Series(np.full(19, 4.5), index=m_idx),
        "USREC": pd.Series(np.zeros(19), index=m_idx),
    }
    panel, _, _ = build_quarterly_panel(raw, start_date="2025-01-01")
    # 2025Q4 is preserved (2 months in UNRATE) and trailing 1-month quarter is excluded
    assert pd.Timestamp("2025-12-31") in panel.index
    assert panel.index.max() == pd.Timestamp("2026-06-30")
    assert len(panel) == 5


def test_lag_order_selection_runs() -> None:
    df = _synthetic_macro_panel()
    tbl = select_var_lag_order(df, max_lags=4)
    assert list(tbl.index) == [1, 2, 3, 4]
    assert tbl["bic"].idxmin() == 1  # true DGP is VAR(1)
    assert tbl["stable"].all()


def test_all_models_fit_and_forecast_shapes() -> None:
    df = _synthetic_macro_panel()
    models = [
        RandomWalkModel(),
        ARModel(lags=2),
        OLSVAR(lags=2),
        BayesianVAR(lags=2, tightness=0.2),
    ]
    for model in models:
        model.fit(df)
        fc = model.forecast(steps=8, n_draws=200, seed=7)
        assert fc.mean.shape == (8, 6)
        assert fc.median.shape == (8, 6)
        assert fc.draws is not None and fc.draws.shape == (200, 8, 6)
        assert (fc.quantiles[0.05].to_numpy() <= fc.quantiles[0.50].to_numpy() + 1e-10).all()
        assert (fc.quantiles[0.50].to_numpy() <= fc.quantiles[0.95].to_numpy() + 1e-10).all()
        assert fc.index[0] == df.index[-1] + pd.offsets.QuarterEnd(1)


def test_bvar_shrinkage_behaves_monotonically() -> None:
    df = _synthetic_macro_panel(n_quarters=80)
    bvar_tight = BayesianVAR(lags=4, tightness=0.05).fit(df)
    bvar_loose = BayesianVAR(lags=4, tightness=10.0).fit(df)
    ols = OLSVAR(lags=4).fit(df)

    # Loose BVAR should approach OLS; tight BVAR should differ more from OLS
    dist_loose = np.linalg.norm(bvar_loose.B_post_ - ols.B_)
    dist_tight = np.linalg.norm(bvar_tight.B_post_ - ols.B_)
    assert dist_loose < dist_tight
    assert max_eigenvalue_modulus(bvar_tight.B_post_, 4) < 1.0


def test_bvar_irf_impact_scaling() -> None:
    df = _synthetic_macro_panel()
    bvar = BayesianVAR(lags=2, tightness=0.2).fit(df)
    irf = bvar.impulse_response("fed_funds", horizon=12, shock_size=1.0, n_draws=200, seed=11)
    assert irf.mean.shape == (13, 6)
    # Contemporaneous impact on fed_funds must equal +1.0
    assert np.isclose(irf.mean.loc[0, "fed_funds"], 1.0, atol=1e-8)
    # Variables ordered before fed_funds have zero contemporaneous impact under Cholesky ordering
    assert np.isclose(irf.mean.loc[0, "gdp_growth"], 0.0, atol=1e-8)
    assert np.isclose(irf.mean.loc[0, "capex_growth"], 0.0, atol=1e-8)
    assert np.isclose(irf.mean.loc[0, "core_pce_inflation"], 0.0, atol=1e-8)
    assert np.isclose(irf.mean.loc[0, "unemployment"], 0.0, atol=1e-8)


def test_bvar_conditional_forecast_hits_exact_targets() -> None:
    df = _synthetic_macro_panel()
    bvar = BayesianVAR(lags=2, tightness=0.2).fit(df)
    target_ff = [5.5, 5.5, 5.25, 5.0, None, None, None, None]
    cond = bvar.conditional_forecast(
        conditions={"fed_funds": target_ff}, steps=8, n_draws=150, seed=19
    )
    assert cond.draws is not None
    ff_idx = bvar.columns_.index("fed_funds")
    # Every single Monte Carlo draw must hit the constrained horizons exactly
    for h_idx in range(4):
        assert np.allclose(cond.draws[:, h_idx, ff_idx], target_ff[h_idx], atol=1e-7)
    # Unconstrained horizons should have positive dispersion
    assert cond.draws[:, 7, ff_idx].std() > 0.05

    # Also test conditioning directly on capex_growth (e.g., 2027 AI CapEx slowdown scenario)
    target_capex = [None, -5.0, -5.0, -2.0, -2.0, None, None, None]
    cond_capex = bvar.conditional_forecast(
        conditions={"capex_growth": target_capex}, steps=8, n_draws=100, seed=23
    )
    capex_idx = bvar.columns_.index("capex_growth")
    for h_idx, val in enumerate(target_capex):
        if val is not None:
            assert np.allclose(cond_capex.draws[:, h_idx, capex_idx], val, atol=1e-5)


def test_expanding_backtest_and_summary() -> None:
    df = _synthetic_macro_panel(n_quarters=110)
    factories = {
        "RandomWalk": lambda: RandomWalkModel(),
        "AR(2)": lambda: ARModel(lags=2),
        "BVAR(2)": lambda: BayesianVAR(lags=2, tightness=0.2),
    }
    bt = run_expanding_backtest(
        df,
        model_factories=factories,
        start_origin=str(df.index[85].date()),
        horizons=(1, 4),
        min_train_obs=60,
        probabilistic_models=("BVAR(2)",),
        n_draws=80,
    )
    summary = summarize_backtest(bt, baseline_model="RandomWalk")
    assert set(summary["model"].unique()) == {"RandomWalk", "AR(2)", "BVAR(2)"}
    assert set(summary["horizon"].unique()) == {1, 4}
    assert (summary["rmse"] > 0).all()
    rw_rel = summary.loc[summary["model"] == "RandomWalk", "rel_rmse"]
    assert np.allclose(rw_rel, 1.0)
