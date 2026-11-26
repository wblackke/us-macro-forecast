"""Publication-grade Matplotlib visualizations for US macroeconomic forecasting."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import VARIABLE_LABELS, VARIABLE_SHORT_LABELS, VARIABLE_UNITS
from .evaluation import BacktestResult
from .models import ConditionalForecastResult, ForecastResult, IRFResult

# Clean, colorblind-friendly palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2C6E91",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "crimson": "#C0392B",
    "slate": "#5D6D7E",
    "light_gray": "#DCE1E6",
    "recession": "#D5D8DC",
}

MODEL_COLORS = {
    "RandomWalk": "#7F8C8D",
    "AR(4)": "#E9A03B",
    "VAR(4)": "#C0392B",
    "BVAR(4)": "#1B365D",
}


def apply_chart_style() -> None:
    """Apply consistent publication-style Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#EAECEF",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E0E0E0",
            "legend.fontsize": 8.5,
        }
    )


def _shade_recessions(ax: plt.Axes, recession: Optional[pd.Series], x_min: pd.Timestamp, x_max: pd.Timestamp) -> None:
    """Shade NBER recession quarters on a time-series axis."""
    if recession is None or recession.empty:
        return
    rec = recession.loc[(recession.index >= x_min) & (recession.index <= x_max)]
    in_rec = False
    start_dt = None
    for dt, flag in rec.items():
        if flag >= 0.5 and not in_rec:
            in_rec = True
            start_dt = dt - pd.offsets.QuarterEnd(1)
        elif flag < 0.5 and in_rec:
            ax.axvspan(start_dt, dt, color=PALETTE["recession"], alpha=0.55, zorder=0)
            in_rec = False
    if in_rec and start_dt is not None:
        ax.axvspan(start_dt, rec.index[-1], color=PALETTE["recession"], alpha=0.55, zorder=0)


def plot_macro_history(
    panel: pd.DataFrame,
    recession: Optional[pd.Series] = None,
    title: str = "US Macroeconomic History (Quarterly, NBER Recessions Shaded)",
) -> plt.Figure:
    """Plot all core macroeconomic series with NBER recession shading."""
    apply_chart_style()
    cols = list(panel.columns)
    n = len(cols)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.55 * n), sharex=True)
    if n == 1:
        axes = [axes]

    x_min, x_max = panel.index.min(), panel.index.max()
    for ax, col in zip(axes, cols):
        _shade_recessions(ax, recession, x_min, x_max)
        ax.plot(panel.index, panel[col], color=PALETTE["navy"], linewidth=1.4, zorder=3)
        if col in ("gdp_growth", "capex_growth", "term_spread"):
            ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9, zorder=2)
        if col == "core_pce_inflation":
            ax.axhline(2.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.1, label="Fed 2% Target", zorder=2)
            ax.legend(loc="upper right")
        ax.set_title(VARIABLE_LABELS.get(col, col), loc="left")
        ax.set_ylabel(VARIABLE_UNITS.get(col, ""))

    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


def plot_lag_selection(lag_table: pd.DataFrame) -> plt.Figure:
    """Plot AIC, BIC, and HQIC information criteria across candidate VAR lag lengths."""
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    lags = lag_table.index.to_numpy()
    for col, color, marker in [
        ("aic", PALETTE["navy"], "o"),
        ("bic", PALETTE["crimson"], "s"),
        ("hqic", PALETTE["teal"], "^"),
    ]:
        ax.plot(lags, lag_table[col], marker=marker, linewidth=2.0, color=color, label=col.upper())
        best_lag = int(lag_table[col].idxmin())
        best_val = float(lag_table.loc[best_lag, col])
        ax.scatter([best_lag], [best_val], s=95, edgecolor="black", facecolor=color, zorder=5)

    ax.set_xticks(lags)
    ax.set_xlabel("Lag Order (Quarters)")
    ax.set_ylabel("Information Criterion (Lower is Better)")
    ax.set_title("VAR Lag Order Selection (Common Sample, COVID-Adjusted)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_backtest_rmse(
    summary_df: pd.DataFrame,
    metric: str = "rel_rmse",
    title: str = "Out-of-Sample Forecast Accuracy (Relative RMSE vs. Random Walk; < 1 Beats Benchmark)",
) -> plt.Figure:
    """Bar chart comparing forecast accuracy across models and horizons for each variable."""
    apply_chart_style()
    variables = list(dict.fromkeys(summary_df["variable"]))
    models = list(dict.fromkeys(summary_df["model"]))
    horizons = sorted(summary_df["horizon"].unique())

    n_vars = len(variables)
    ncols = 2
    nrows = int(np.ceil(n_vars / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    x = np.arange(len(horizons))
    width = 0.78 / max(len(models), 1)

    for idx, var in enumerate(variables):
        ax = axes_flat[idx]
        sub = summary_df[summary_df["variable"] == var]
        for m_i, model in enumerate(models):
            m_sub = sub[sub["model"] == model].set_index("horizon").reindex(horizons)
            offset = (m_i - (len(models) - 1) / 2.0) * width
            color = MODEL_COLORS.get(model, PALETTE["blue"])
            ax.bar(
                x + offset,
                m_sub[metric].to_numpy(),
                width=width * 0.92,
                color=color,
                label=model,
                alpha=0.9,
            )
        if metric == "rel_rmse":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=4)
            ax.set_ylabel("RMSE / RW RMSE")
        else:
            ax.set_ylabel(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}Q" for h in horizons])
        ax.set_title(VARIABLE_SHORT_LABELS.get(var, var), loc="left")
        if idx == 0:
            ax.legend(ncol=2, loc="upper right")

    for j in range(n_vars, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_backtest_paths(
    backtest: BacktestResult,
    recession: Optional[pd.Series] = None,
    horizon: int = 4,
    variables: Sequence[str] = ("gdp_growth", "core_pce_inflation", "unemployment"),
    model_name: str = "BVAR(4)",
) -> plt.Figure:
    """Plot realized values vs. out-of-sample h-quarter-ahead BVAR forecasts with 90% bands."""
    apply_chart_style()
    df = backtest.records
    sub = df[(df["horizon"] == horizon) & (df["model"] == model_name)].sort_values("target_date")

    fig, axes = plt.subplots(len(variables), 1, figsize=(12, 3.0 * len(variables)), sharex=True)
    if len(variables) == 1:
        axes = [axes]

    x_min, x_max = sub["target_date"].min(), sub["target_date"].max()
    for ax, var in zip(axes, variables):
        vdf = sub[sub["variable"] == var]
        _shade_recessions(ax, recession, x_min, x_max)
        ax.fill_between(
            vdf["target_date"],
            vdf["q05"],
            vdf["q95"],
            color=PALETTE["blue"],
            alpha=0.18,
            label="90% Predictive Band",
        )
        ax.plot(
            vdf["target_date"],
            vdf["actual"],
            color="black",
            linewidth=1.6,
            label="Actual Realized",
        )
        ax.plot(
            vdf["target_date"],
            vdf["forecast"],
            color=PALETTE["crimson"],
            linewidth=1.5,
            linestyle="--",
            label=f"{model_name} ({horizon}Q-Ahead Forecast)",
        )
        if var == "gdp_growth":
            ax.set_ylim(-12, 12)
        ax.set_title(VARIABLE_LABELS.get(var, var), loc="left")
        ax.set_ylabel(VARIABLE_UNITS.get(var, ""))
        if var == variables[0]:
            ax.legend(loc="upper right", ncol=3)

    fig.suptitle(
        f"Out-of-Sample {horizon}-Quarter-Ahead {model_name} Forecasts vs. Actuals",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_fan_charts(
    panel: pd.DataFrame,
    forecast: ForecastResult,
    history_quarters: int = 24,
    title: str = "US Macroeconomic Forecast Fan Charts (Bayesian VAR with Minnesota Prior)",
) -> plt.Figure:
    """Plot recent US macro history seamlessly joined with probabilistic BVAR fan charts."""
    apply_chart_style()
    hist = panel.iloc[-history_quarters:]
    cols = forecast.columns
    n_vars = len(cols)
    ncols = 2
    nrows = int(np.ceil(n_vars / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    last_dt = hist.index[-1]
    fc_idx = pd.DatetimeIndex([last_dt]).append(forecast.index)

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        last_val = float(hist[col].iloc[-1])

        ax.plot(hist.index, hist[col], color="black", linewidth=1.8, label="Historical")

        med = np.concatenate([[last_val], forecast.median[col].to_numpy()])
        q16 = np.concatenate([[last_val], forecast.quantiles[0.16][col].to_numpy()])
        q84 = np.concatenate([[last_val], forecast.quantiles[0.84][col].to_numpy()])
        q05 = np.concatenate([[last_val], forecast.quantiles[0.05][col].to_numpy()])
        q95 = np.concatenate([[last_val], forecast.quantiles[0.95][col].to_numpy()])

        ax.fill_between(fc_idx, q05, q95, color=PALETTE["blue"], alpha=0.16, label="90% Band")
        ax.fill_between(fc_idx, q16, q84, color=PALETTE["blue"], alpha=0.34, label="68% Band")
        ax.plot(fc_idx, med, color=PALETTE["navy"], linewidth=2.1, marker="o", markersize=3.5, label="Median Forecast")

        ax.axvline(last_dt, color="#777777", linestyle=":", linewidth=1.0)
        if col in ("gdp_growth", "capex_growth", "term_spread"):
            ax.axhline(0.0, color="#999999", linestyle="--", linewidth=0.8)
        if col == "core_pce_inflation":
            ax.axhline(2.0, color=PALETTE["crimson"], linestyle="--", linewidth=0.9, label="Fed 2% Target")

        ax.set_title(VARIABLE_LABELS.get(col, col), loc="left")
        ax.set_ylabel(VARIABLE_UNITS.get(col, ""))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i == 0:
            ax.legend(loc="best", ncol=2)

    for j in range(n_vars, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_irfs(
    irf: IRFResult,
    title: Optional[str] = None,
) -> plt.Figure:
    """Plot orthogonalized impulse response functions with 68% and 90% posterior credible bands."""
    apply_chart_style()
    cols = irf.variables
    n_vars = len(cols)
    ncols = 2
    nrows = int(np.ceil(n_vars / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    h = irf.horizons

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.fill_between(
            h, irf.quantiles[0.05][col], irf.quantiles[0.95][col],
            color=PALETTE["teal"], alpha=0.16, label="90% Credible Band",
        )
        ax.fill_between(
            h, irf.quantiles[0.16][col], irf.quantiles[0.84][col],
            color=PALETTE["teal"], alpha=0.35, label="68% Credible Band",
        )
        ax.plot(h, irf.median[col], color=PALETTE["navy"], linewidth=2.0, label="Posterior Median")
        ax.set_title(f"Response of {VARIABLE_SHORT_LABELS.get(col, col)}", loc="left")
        ax.set_xlabel("Quarters After Shock")
        ax.set_ylabel(VARIABLE_UNITS.get(col, ""))
        ax.set_xticks(h[::2])
        if i == 0:
            ax.legend(loc="best")

    for j in range(n_vars, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if title is None:
        shock_lbl = VARIABLE_SHORT_LABELS.get(irf.shock_variable, irf.shock_variable)
        title = f"Impulse Responses to a +{irf.shock_size:.2f} Shock in {shock_lbl}"
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_scenario_comparison(
    panel: pd.DataFrame,
    unconditional: ForecastResult,
    scenarios: Mapping[str, ConditionalForecastResult],
    history_quarters: int = 12,
    title: str = "Monetary Policy Scenario Comparison (Conditional BVAR Forecasts)",
) -> plt.Figure:
    """Compare unconditional BVAR forecast against conditional Fed policy scenarios."""
    apply_chart_style()
    hist = panel.iloc[-history_quarters:]
    cols = unconditional.columns
    n_vars = len(cols)
    ncols = 2
    nrows = int(np.ceil(n_vars / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    last_dt = hist.index[-1]
    fc_idx = pd.DatetimeIndex([last_dt]).append(unconditional.index)
    scenario_colors = [PALETTE["crimson"], PALETTE["teal"], PALETTE["amber"], PALETTE["blue"]]

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        last_val = float(hist[col].iloc[-1])
        ax.plot(hist.index, hist[col], color="black", linewidth=1.7, label="Historical")

        uncond_path = np.concatenate([[last_val], unconditional.median[col].to_numpy()])
        ax.plot(
            fc_idx, uncond_path, color=PALETTE["navy"], linewidth=2.0, linestyle="--", label="Baseline (Unconditional)"
        )

        for s_idx, (name, res) in enumerate(scenarios.items()):
            path = np.concatenate([[last_val], res.median[col].to_numpy()])
            color = scenario_colors[s_idx % len(scenario_colors)]
            ax.plot(fc_idx, path, color=color, linewidth=2.1, marker="o", markersize=3.2, label=name)

        ax.axvline(last_dt, color="#777777", linestyle=":", linewidth=1.0)
        if col in ("gdp_growth", "capex_growth", "term_spread"):
            ax.axhline(0.0, color="#999999", linestyle="--", linewidth=0.8)
        if col == "core_pce_inflation":
            ax.axhline(2.0, color="#888888", linestyle=":", linewidth=0.9)
        ax.set_title(VARIABLE_LABELS.get(col, col), loc="left")
        ax.set_ylabel(VARIABLE_UNITS.get(col, ""))
        ax.xaxis.set_major_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i == 0:
            ax.legend(loc="best")

    for j in range(n_vars, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig
