"""Macroeconomic forecasting models: Random Walk, AR(p), OLS VAR(p), and Minnesota-Prior Bayesian VAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# Default Lenza & Primiceri (2022)-inspired residual scale multipliers for COVID-19 quarters.
# Downweighting these extreme outlier quarters preserves lag continuity without distorting
# VAR slope coefficients and covariance estimates.
DEFAULT_COVID_SCALES: Dict[str, float] = {
    "2020Q2": 8.0,
    "2020Q3": 6.0,
    "2020Q4": 3.0,
}

# Economically motivated Minnesota prior means on each variable's own first lag:
# stationary growth rates shrink toward 0 (mean-reverting), while persistent level
# series shrink closer to a random walk.
DEFAULT_PRIOR_MEANS: Dict[str, float] = {
    "gdp_growth": 0.0,
    "capex_growth": 0.0,
    "core_pce_inflation": 0.5,
    "unemployment": 0.9,
    "fed_funds": 0.9,
    "term_spread": 0.8,
}


@dataclass
class ForecastResult:
    """Container for point and probabilistic multi-step forecasts."""

    index: pd.DatetimeIndex
    columns: List[str]
    mean: pd.DataFrame
    median: pd.DataFrame
    quantiles: Dict[float, pd.DataFrame]
    draws: Optional[np.ndarray]
    model_name: str


@dataclass
class IRFResult:
    """Container for orthogonalized impulse response functions."""

    horizons: np.ndarray
    variables: List[str]
    shock_variable: str
    shock_size: float
    mean: pd.DataFrame
    median: pd.DataFrame
    quantiles: Dict[float, pd.DataFrame]
    draws: Optional[np.ndarray]


@dataclass
class ConditionalForecastResult(ForecastResult):
    """Container for Waggoner-Zha conditional scenario forecasts."""

    conditions: Dict[str, pd.Series]
    unconditional_mean: pd.DataFrame


def future_quarter_index(last_date: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
    """Return the next `steps` quarter-end timestamps after `last_date`."""
    start = pd.Timestamp(last_date) + pd.offsets.QuarterEnd(1)
    return pd.date_range(start=start, periods=steps, freq="QE")


def _build_var_matrices(
    df: pd.DataFrame, lags: int
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build regression matrices Y (T_eff x K) and X (T_eff x (1 + K*lags))."""
    if lags < 1:
        raise ValueError("lags must be >= 1")
    values = df.to_numpy(dtype=float)
    n_obs, k = values.shape
    if n_obs <= lags + 2:
        raise ValueError(f"Not enough observations ({n_obs}) for lags={lags}")

    y = values[lags:]
    x_cols = [np.ones((n_obs - lags, 1), dtype=float)]
    for lag in range(1, lags + 1):
        x_cols.append(values[lags - lag : n_obs - lag])
    x = np.hstack(x_cols)
    dates = df.index[lags:]
    return y, x, dates


def _observation_weights(
    dates: pd.DatetimeIndex,
    covid_adjust: bool = True,
    covid_scales: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
    """Compute row weights w_t = 1 / s_t for heteroskedastic COVID outlier downweighting."""
    weights = np.ones(len(dates), dtype=float)
    if not covid_adjust:
        return weights
    scales = DEFAULT_COVID_SCALES if covid_scales is None else covid_scales
    if not scales:
        return weights
    q_labels = dates.to_period("Q").astype(str)
    for i, q in enumerate(q_labels):
        if q in scales and scales[q] > 0:
            weights[i] = 1.0 / float(scales[q])
    return weights


def companion_matrix(B: np.ndarray, lags: int) -> np.ndarray:
    """Construct the (K*p x K*p) companion matrix from B (shape (1+K*p, K)).

    Note: In row-major regression Y = X B + E, the lag-l coefficient matrix
    acting on column vectors y_{t-l} is A_l = B_l.T.
    """
    k = B.shape[1]
    kp = k * lags
    comp = np.zeros((kp, kp), dtype=float)
    for lag in range(lags):
        b_l = B[1 + lag * k : 1 + (lag + 1) * k, :]
        comp[:k, lag * k : (lag + 1) * k] = b_l.T
    if lags > 1:
        comp[k:, : kp - k] = np.eye(kp - k)
    return comp


def max_eigenvalue_modulus(B: np.ndarray, lags: int) -> float:
    """Return the spectral radius of the VAR companion matrix (< 1 implies stability)."""
    eigvals = np.linalg.eigvals(companion_matrix(B, lags))
    return float(np.max(np.abs(eigvals)))


def ma_coefficients(B: np.ndarray, lags: int, horizon: int) -> np.ndarray:
    """Compute reduced-form MA(infinity) matrices Phi_0, ..., Phi_horizon (shape (H+1, K, K))."""
    k = B.shape[1]
    a_mats = [B[1 + lag * k : 1 + (lag + 1) * k, :].T for lag in range(lags)]
    phi = np.zeros((horizon + 1, k, k), dtype=float)
    phi[0] = np.eye(k)
    for h in range(1, horizon + 1):
        acc = np.zeros((k, k), dtype=float)
        for lag in range(1, min(h, lags) + 1):
            acc += a_mats[lag - 1] @ phi[h - lag]
        phi[h] = acc
    return phi


def _iterate_var_deterministic(
    B: np.ndarray, history: np.ndarray, lags: int, steps: int
) -> np.ndarray:
    """Iterate a VAR(p) forward deterministically from the last `lags` observations."""
    k = B.shape[1]
    buf = history[-lags:].copy()  # shape (lags, K), chronological
    preds = np.zeros((steps, k), dtype=float)
    for h in range(steps):
        x = np.empty(1 + k * lags, dtype=float)
        x[0] = 1.0
        for lag in range(1, lags + 1):
            x[1 + (lag - 1) * k : 1 + lag * k] = buf[-lag]
        y_next = x @ B
        preds[h] = y_next
        buf = np.vstack([buf[1:], y_next]) if lags > 1 else y_next.reshape(1, -1)
    return preds


def _iterate_var_with_shocks(
    B: np.ndarray, history: np.ndarray, lags: int, shocks: np.ndarray
) -> np.ndarray:
    """Iterate a VAR(p) forward given realized shock sequence `shocks` (steps x K)."""
    steps, k = shocks.shape
    buf = history[-lags:].copy()
    preds = np.zeros((steps, k), dtype=float)
    for h in range(steps):
        x = np.empty(1 + k * lags, dtype=float)
        x[0] = 1.0
        for lag in range(1, lags + 1):
            x[1 + (lag - 1) * k : 1 + lag * k] = buf[-lag]
        y_next = x @ B + shocks[h]
        preds[h] = y_next
        buf = np.vstack([buf[1:], y_next]) if lags > 1 else y_next.reshape(1, -1)
    return preds


def _summarize_draws(
    draws: np.ndarray,
    index: pd.Index,
    columns: List[str],
    quantiles: Sequence[float],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[float, pd.DataFrame]]:
    """Aggregate Monte Carlo draws (n_draws x H x K) into mean, median, and quantile DataFrames."""
    mean_df = pd.DataFrame(draws.mean(axis=0), index=index, columns=columns)
    median_df = pd.DataFrame(np.median(draws, axis=0), index=index, columns=columns)
    q_dfs = {
        float(q): pd.DataFrame(np.quantile(draws, q, axis=0), index=index, columns=columns)
        for q in quantiles
    }
    return mean_df, median_df, q_dfs


def _sample_multivariate_normal_psd(
    mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample from a possibly singular positive-semidefinite multivariate normal distribution."""
    cov_sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals = np.maximum(eigvals, 0.0)
    z = rng.standard_normal(len(mean))
    return mean + eigvecs @ (np.sqrt(eigvals) * z)


def _waggoner_zha_conditional_shocks(
    B: np.ndarray,
    Sigma: np.ndarray,
    history: np.ndarray,
    lags: int,
    steps: int,
    constraint_rows: List[Tuple[int, int, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw future reduced-form shocks conditional on linear path constraints (Waggoner & Zha 1999).

    Parameters
    ----------
    constraint_rows : list of (horizon_idx, var_idx, target_value)
        Each tuple specifies y_{T + horizon_idx + 1, var_idx} == target_value.
    """
    k = B.shape[1]
    uncond = _iterate_var_deterministic(B, history, lags, steps)
    if not constraint_rows:
        L = np.linalg.cholesky(0.5 * (Sigma + Sigma.T) + 1e-12 * np.eye(k))
        return rng.standard_normal((steps, k)) @ L.T

    phi = ma_coefficients(B, lags, steps - 1)
    q = len(constraint_rows)
    hk = steps * k
    R = np.zeros((q, hk), dtype=float)
    r = np.zeros(q, dtype=float)

    for c_idx, (h_idx, v_idx, target_val) in enumerate(constraint_rows):
        r[c_idx] = target_val - uncond[h_idx, v_idx]
        for j in range(h_idx + 1):
            R[c_idx, j * k : (j + 1) * k] = phi[h_idx - j, v_idx, :]

    # Omega = I_H \otimes Sigma -> Omega @ R.T computed block-by-block
    Sigma_sym = 0.5 * (Sigma + Sigma.T)
    Omega = np.kron(np.eye(steps), Sigma_sym)
    G = Omega @ R.T  # (HK x q)
    M = R @ G  # (q x q)
    M = 0.5 * (M + M.T) + 1e-12 * np.eye(q)

    alpha = np.linalg.solve(M, r)
    mu_eps = G @ alpha
    cov_eps = Omega - G @ np.linalg.solve(M, G.T)
    eps_vec = _sample_multivariate_normal_psd(mu_eps, cov_eps, rng)
    return eps_vec.reshape(steps, k)


def _parse_conditions(
    conditions: Mapping[str, Sequence[Optional[float]]],
    columns: List[str],
    steps: int,
) -> List[Tuple[int, int, float]]:
    """Validate and convert a dictionary of scenario paths into (h_idx, var_idx, value) tuples."""
    rows: List[Tuple[int, int, float]] = []
    for var_name, path in conditions.items():
        if var_name not in columns:
            raise ValueError(f"Unknown condition variable '{var_name}'. Available: {columns}")
        v_idx = columns.index(var_name)
        for h_idx, val in enumerate(path):
            if h_idx >= steps:
                break
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            rows.append((h_idx, v_idx, float(val)))
    return rows


def select_var_lag_order(
    df: pd.DataFrame,
    max_lags: int = 8,
    covid_adjust: bool = True,
    covid_scales: Optional[Mapping[str, float]] = None,
) -> pd.DataFrame:
    """Compare VAR(p) lag orders p=1..max_lags on a common sample using AIC, BIC, and HQIC."""
    values = df.to_numpy(dtype=float)
    n_obs, k = values.shape
    t_eff = n_obs - max_lags
    if t_eff <= k * max_lags + 5:
        raise ValueError("Sample too short for requested max_lags.")

    common_dates = df.index[max_lags:]
    weights = _observation_weights(common_dates, covid_adjust=covid_adjust, covid_scales=covid_scales)
    y_common = values[max_lags:]
    yw = y_common * weights[:, None]

    records = []
    for p in range(1, max_lags + 1):
        x_cols = [np.ones((t_eff, 1), dtype=float)]
        for lag in range(1, p + 1):
            x_cols.append(values[max_lags - lag : n_obs - lag])
        x = np.hstack(x_cols)
        xw = x * weights[:, None]

        B, _, _, _ = np.linalg.lstsq(xw, yw, rcond=None)
        resid = yw - xw @ B
        sigma_mle = (resid.T @ resid) / t_eff
        sign, logdet = np.linalg.slogdet(sigma_mle)
        if sign <= 0:
            logdet = np.nan

        n_params = p * k * k
        aic = logdet + (2.0 * n_params) / t_eff
        bic = logdet + (np.log(t_eff) * n_params) / t_eff
        hqic = logdet + (2.0 * np.log(np.log(t_eff)) * n_params) / t_eff
        root = max_eigenvalue_modulus(B, p)
        records.append(
            {
                "lags": p,
                "aic": aic,
                "bic": bic,
                "hqic": hqic,
                "log_det_sigma": logdet,
                "max_root": root,
                "stable": root < 1.0,
            }
        )
    return pd.DataFrame(records).set_index("lags")


class RandomWalkModel:
    """No-change Random Walk benchmark: E[y_{T+h} | F_T] = y_T."""

    name = "RandomWalk"

    def __init__(self, covid_adjust: bool = True) -> None:
        self.covid_adjust = covid_adjust
        self.columns_: List[str] = []
        self.last_date_: Optional[pd.Timestamp] = None
        self.last_values_: Optional[np.ndarray] = None
        self.diff_cov_: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame) -> "RandomWalkModel":
        self.columns_ = list(df.columns)
        self.last_date_ = df.index[-1]
        self.last_values_ = df.iloc[-1].to_numpy(dtype=float)
        diffs = df.diff().dropna()
        w = _observation_weights(diffs.index, covid_adjust=self.covid_adjust)
        dw = diffs.to_numpy(dtype=float) * w[:, None]
        self.diff_cov_ = (dw.T @ dw) / max(len(diffs) - 1, 1)
        return self

    def forecast(
        self,
        steps: int = 8,
        n_draws: int = 1000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
    ) -> ForecastResult:
        assert self.last_values_ is not None and self.last_date_ is not None and self.diff_cov_ is not None
        idx = future_quarter_index(self.last_date_, steps)
        k = len(self.columns_)
        mean_mat = np.tile(self.last_values_, (steps, 1))
        mean_df = pd.DataFrame(mean_mat, index=idx, columns=self.columns_)

        rng = np.random.default_rng(seed)
        cov_sym = 0.5 * (self.diff_cov_ + self.diff_cov_.T) + 1e-10 * np.eye(k)
        L = np.linalg.cholesky(cov_sym)
        shocks = rng.standard_normal((n_draws, steps, k)) @ L.T
        draws = self.last_values_[None, None, :] + np.cumsum(shocks, axis=1)
        _, median_df, q_dfs = _summarize_draws(draws, idx, self.columns_, quantiles)
        return ForecastResult(
            index=idx,
            columns=self.columns_,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=draws,
            model_name=self.name,
        )


class ARModel:
    """Univariate AR(p) benchmark fitted independently to each macroeconomic series."""

    def __init__(
        self,
        lags: int = 4,
        covid_adjust: bool = True,
        covid_scales: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.lags = lags
        self.covid_adjust = covid_adjust
        self.covid_scales = covid_scales
        self.name = f"AR({lags})"
        self.columns_: List[str] = []
        self.coefs_: Dict[str, np.ndarray] = {}
        self.sigmas_: Dict[str, float] = {}
        self.history_: Optional[np.ndarray] = None
        self.last_date_: Optional[pd.Timestamp] = None

    def fit(self, df: pd.DataFrame) -> "ARModel":
        self.columns_ = list(df.columns)
        self.last_date_ = df.index[-1]
        self.history_ = df.iloc[-self.lags :].to_numpy(dtype=float)
        dates = df.index[self.lags :]
        w = _observation_weights(dates, covid_adjust=self.covid_adjust, covid_scales=self.covid_scales)

        for col in self.columns_:
            vals = df[col].to_numpy(dtype=float)
            n = len(vals)
            y = vals[self.lags :]
            x_cols = [np.ones(n - self.lags)]
            for lag in range(1, self.lags + 1):
                x_cols.append(vals[self.lags - lag : n - lag])
            X = np.column_stack(x_cols)
            beta, _, _, _ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
            resid = (y - X @ beta) * w
            dof = max(len(y) - X.shape[1], 1)
            self.coefs_[col] = beta
            self.sigmas_[col] = float(np.sqrt((resid @ resid) / dof))
        return self

    def forecast(
        self,
        steps: int = 8,
        n_draws: int = 1000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
    ) -> ForecastResult:
        assert self.history_ is not None and self.last_date_ is not None
        idx = future_quarter_index(self.last_date_, steps)
        k = len(self.columns_)
        point = np.zeros((steps, k), dtype=float)
        rng = np.random.default_rng(seed)
        draws = np.zeros((n_draws, steps, k), dtype=float)

        for j, col in enumerate(self.columns_):
            beta = self.coefs_[col]
            sigma = self.sigmas_[col]
            # Point forecast
            buf = self.history_[:, j].copy()
            for h in range(steps):
                x = np.concatenate([[1.0], buf[::-1]])
                y_next = float(x @ beta)
                point[h, j] = y_next
                buf = np.append(buf[1:], y_next) if self.lags > 1 else np.array([y_next])

            # Monte Carlo predictive paths
            buf_mc = np.tile(self.history_[:, j], (n_draws, 1))
            eps = rng.normal(0.0, sigma, size=(n_draws, steps))
            for h in range(steps):
                x_mc = np.column_stack([np.ones(n_draws), buf_mc[:, ::-1]])
                y_mc = x_mc @ beta + eps[:, h]
                draws[:, h, j] = y_mc
                if self.lags > 1:
                    buf_mc = np.column_stack([buf_mc[:, 1:], y_mc])
                else:
                    buf_mc = y_mc[:, None]

        mean_df = pd.DataFrame(point, index=idx, columns=self.columns_)
        _, median_df, q_dfs = _summarize_draws(draws, idx, self.columns_, quantiles)
        return ForecastResult(
            index=idx,
            columns=self.columns_,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=draws,
            model_name=self.name,
        )


class OLSVAR:
    """Frequentist OLS Vector Autoregression VAR(p) with optional COVID heteroskedastic weighting."""

    def __init__(
        self,
        lags: int = 4,
        covid_adjust: bool = True,
        covid_scales: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.lags = lags
        self.covid_adjust = covid_adjust
        self.covid_scales = covid_scales
        self.name = f"VAR({lags})"
        self.columns_: List[str] = []
        self.B_: Optional[np.ndarray] = None
        self.Sigma_: Optional[np.ndarray] = None
        self.residuals_: Optional[pd.DataFrame] = None
        self.history_: Optional[np.ndarray] = None
        self.last_date_: Optional[pd.Timestamp] = None
        self.max_root_: float = np.nan

    def fit(self, df: pd.DataFrame) -> "OLSVAR":
        self.columns_ = list(df.columns)
        self.last_date_ = df.index[-1]
        self.history_ = df.iloc[-self.lags :].to_numpy(dtype=float)
        Y, X, dates = _build_var_matrices(df, self.lags)
        w = _observation_weights(dates, covid_adjust=self.covid_adjust, covid_scales=self.covid_scales)
        Yw = Y * w[:, None]
        Xw = X * w[:, None]

        B, _, _, _ = np.linalg.lstsq(Xw, Yw, rcond=None)
        resid_w = Yw - Xw @ B
        dof = max(Y.shape[0] - X.shape[1], 1)
        Sigma = (resid_w.T @ resid_w) / dof

        self.B_ = B
        self.Sigma_ = 0.5 * (Sigma + Sigma.T)
        self.residuals_ = pd.DataFrame(Y - X @ B, index=dates, columns=self.columns_)
        self.max_root_ = max_eigenvalue_modulus(B, self.lags)
        return self

    def forecast(
        self,
        steps: int = 8,
        n_draws: int = 1000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
    ) -> ForecastResult:
        assert self.B_ is not None and self.Sigma_ is not None and self.history_ is not None and self.last_date_ is not None
        idx = future_quarter_index(self.last_date_, steps)
        k = len(self.columns_)
        point = _iterate_var_deterministic(self.B_, self.history_, self.lags, steps)
        mean_df = pd.DataFrame(point, index=idx, columns=self.columns_)

        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(self.Sigma_ + 1e-10 * np.eye(k))
        draws = np.zeros((n_draws, steps, k), dtype=float)
        for s in range(n_draws):
            shocks = rng.standard_normal((steps, k)) @ L.T
            draws[s] = _iterate_var_with_shocks(self.B_, self.history_, self.lags, shocks)
        _, median_df, q_dfs = _summarize_draws(draws, idx, self.columns_, quantiles)
        return ForecastResult(
            index=idx,
            columns=self.columns_,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=draws,
            model_name=self.name,
        )


class BayesianVAR:
    """Conjugate Normal-Inverse-Wishart Bayesian VAR with Minnesota Prior (Bańbura-Giannone-Reichlin 2010).

    Hyperparameters
    ---------------
    lags : int
        Number of quarterly lags p.
    tightness : float
        Overall Minnesota prior tightness lambda_1 (smaller = stronger shrinkage).
    lag_decay : float
        Lag decay exponent d; prior standard deviation shrinks proportionally to l^{-d}.
    prior_means : mapping of str -> float, optional
        Prior mean delta_i on each variable's own first lag.
    intercept_tightness : float
        Prior precision scale epsilon on the constant term (default 1e-4, nearly diffuse).
    covid_adjust : bool
        If True, downweights extreme 2020 COVID-19 outlier quarters (Lenza & Primiceri 2022).
    """

    def __init__(
        self,
        lags: int = 4,
        tightness: float = 0.2,
        lag_decay: float = 2.0,
        prior_means: Optional[Mapping[str, float]] = None,
        intercept_tightness: float = 1e-4,
        covid_adjust: bool = True,
        covid_scales: Optional[Mapping[str, float]] = None,
    ) -> None:
        if tightness <= 0:
            raise ValueError("tightness must be > 0")
        self.lags = lags
        self.tightness = float(tightness)
        self.lag_decay = float(lag_decay)
        self.prior_means = dict(DEFAULT_PRIOR_MEANS if prior_means is None else prior_means)
        self.intercept_tightness = float(intercept_tightness)
        self.covid_adjust = covid_adjust
        self.covid_scales = covid_scales
        self.name = f"BVAR({lags})"

        self.columns_: List[str] = []
        self.B_post_: Optional[np.ndarray] = None
        self.V_post_: Optional[np.ndarray] = None
        self.S_post_: Optional[np.ndarray] = None
        self.nu_post_: int = 0
        self.Sigma_post_mean_: Optional[np.ndarray] = None
        self.ar_scales_: Optional[np.ndarray] = None
        self.residuals_: Optional[pd.DataFrame] = None
        self.history_: Optional[np.ndarray] = None
        self.last_date_: Optional[pd.Timestamp] = None
        self.max_root_: float = np.nan

    def _estimate_ar_scales(self, df: pd.DataFrame) -> np.ndarray:
        """Estimate univariate AR(p) residual standard deviations s_i for Minnesota scaling."""
        ar = ARModel(
            lags=self.lags,
            covid_adjust=self.covid_adjust,
            covid_scales=self.covid_scales,
        ).fit(df)
        scales = np.array([max(ar.sigmas_[c], 1e-4) for c in df.columns], dtype=float)
        return scales

    def _build_minnesota_dummies(self, scales: np.ndarray, columns: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Construct Bańbura-Giannone-Reichlin (2010) Minnesota dummy observations (Y_d, X_d)."""
        k = len(columns)
        p = self.lags
        m = 1 + k * p
        lam = self.tightness
        deltas = np.array([self.prior_means.get(c, 0.5) for c in columns], dtype=float)

        # 1. Lag coefficient prior dummies (K*p rows)
        Y_d1 = np.zeros((k * p, k), dtype=float)
        Y_d1[:k, :] = np.diag(deltas * scales / lam)

        lag_powers = np.diag([float(lag) ** self.lag_decay for lag in range(1, p + 1)])
        X_d1 = np.zeros((k * p, m), dtype=float)
        X_d1[:, 1:] = np.kron(lag_powers, np.diag(scales)) / lam

        # 2. Covariance scale prior dummies (K rows)
        Y_d2 = np.diag(scales)
        X_d2 = np.zeros((k, m), dtype=float)

        # 3. Weakly informative intercept dummy (1 row)
        Y_d3 = np.zeros((1, k), dtype=float)
        X_d3 = np.zeros((1, m), dtype=float)
        X_d3[0, 0] = self.intercept_tightness

        Y_d = np.vstack([Y_d1, Y_d2, Y_d3])
        X_d = np.vstack([X_d1, X_d2, X_d3])
        return Y_d, X_d

    def fit(self, df: pd.DataFrame) -> "BayesianVAR":
        self.columns_ = list(df.columns)
        self.last_date_ = df.index[-1]
        self.history_ = df.iloc[-self.lags :].to_numpy(dtype=float)

        Y, X, dates = _build_var_matrices(df, self.lags)
        w = _observation_weights(dates, covid_adjust=self.covid_adjust, covid_scales=self.covid_scales)
        Yw = Y * w[:, None]
        Xw = X * w[:, None]

        scales = self._estimate_ar_scales(df)
        Y_d, X_d = self._build_minnesota_dummies(scales, self.columns_)

        Y_star = np.vstack([Yw, Y_d])
        X_star = np.vstack([Xw, X_d])

        xtx = X_star.T @ X_star
        xtx = 0.5 * (xtx + xtx.T)
        B_post = np.linalg.solve(xtx, X_star.T @ Y_star)
        V_post = np.linalg.inv(xtx)
        V_post = 0.5 * (V_post + V_post.T)

        resid_star = Y_star - X_star @ B_post
        S_post = resid_star.T @ resid_star
        S_post = 0.5 * (S_post + S_post.T)

        k = Y.shape[1]
        # Posterior IW degrees of freedom: T_eff + T_d - M = T_eff + K
        nu_post = Y.shape[0] + k

        self.ar_scales_ = scales
        self.B_post_ = B_post
        self.V_post_ = V_post
        self.S_post_ = S_post
        self.nu_post_ = nu_post
        self.Sigma_post_mean_ = S_post / max(nu_post - k - 1, 1)
        self.residuals_ = pd.DataFrame(Y - X @ B_post, index=dates, columns=self.columns_)
        self.max_root_ = max_eigenvalue_modulus(B_post, self.lags)
        return self

    def sample_posterior(
        self,
        n_draws: int = 1000,
        seed: int = 42,
        enforce_stability: bool = True,
        max_attempts_factor: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw (B^(s), Sigma^(s)) from the exact Normal-Inverse-Wishart posterior."""
        assert (
            self.B_post_ is not None
            and self.V_post_ is not None
            and self.S_post_ is not None
        )
        rng = np.random.default_rng(seed)
        m, k = self.B_post_.shape
        L_V = np.linalg.cholesky(self.V_post_ + 1e-12 * np.eye(m))

        B_draws = np.zeros((n_draws, m, k), dtype=float)
        Sigma_draws = np.zeros((n_draws, k, k), dtype=float)

        accepted = 0
        attempts = 0
        max_attempts = n_draws * max_attempts_factor
        while accepted < n_draws and attempts < max_attempts:
            attempts += 1
            Sigma_s = stats.invwishart.rvs(df=self.nu_post_, scale=self.S_post_, random_state=rng)
            Sigma_s = 0.5 * (Sigma_s + Sigma_s.T)
            L_S = np.linalg.cholesky(Sigma_s + 1e-12 * np.eye(k))
            Z = rng.standard_normal((m, k))
            B_s = self.B_post_ + L_V @ Z @ L_S.T

            if enforce_stability and max_eigenvalue_modulus(B_s, self.lags) >= 0.999:
                continue

            B_draws[accepted] = B_s
            Sigma_draws[accepted] = Sigma_s
            accepted += 1

        if accepted < n_draws:
            # Fallback to posterior mean if stability filter was very tight
            for i in range(accepted, n_draws):
                B_draws[i] = self.B_post_
                Sigma_draws[i] = self.Sigma_post_mean_

        return B_draws, Sigma_draws

    def forecast(
        self,
        steps: int = 8,
        n_draws: int = 2000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
        enforce_stability: bool = True,
    ) -> ForecastResult:
        """Generate posterior predictive forecasts capturing both parameter and shock uncertainty."""
        assert self.history_ is not None and self.last_date_ is not None
        idx = future_quarter_index(self.last_date_, steps)
        k = len(self.columns_)
        B_draws, Sigma_draws = self.sample_posterior(
            n_draws=n_draws, seed=seed, enforce_stability=enforce_stability
        )
        rng = np.random.default_rng(seed + 1)
        draws = np.zeros((n_draws, steps, k), dtype=float)

        for s in range(n_draws):
            L_S = np.linalg.cholesky(Sigma_draws[s] + 1e-12 * np.eye(k))
            shocks = rng.standard_normal((steps, k)) @ L_S.T
            draws[s] = _iterate_var_with_shocks(B_draws[s], self.history_, self.lags, shocks)

        mean_df, median_df, q_dfs = _summarize_draws(draws, idx, self.columns_, quantiles)
        return ForecastResult(
            index=idx,
            columns=self.columns_,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=draws,
            model_name=self.name,
        )

    def impulse_response(
        self,
        shock_var: str,
        horizon: int = 16,
        shock_size: Optional[float] = 1.0,
        n_draws: int = 1000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
    ) -> IRFResult:
        """Compute Cholesky-identified orthogonalized Impulse Response Functions (IRFs).

        Variables should be ordered from slow-moving real/price series to policy rate to
        fast-moving financial spreads (Christiano-Eichenbaum-Evans recursive ordering).

        Parameters
        ----------
        shock_var : str
            Name of the shocked variable.
        horizon : int
            Maximum response horizon in quarters (returns h = 0..horizon).
        shock_size : float or None
            If a float (e.g. 1.0 for +100 bps), scales the shock so contemporaneous impact on
            `shock_var` equals `shock_size`. If None, uses a +1 standard deviation shock.
        """
        if shock_var not in self.columns_:
            raise ValueError(f"Unknown shock_var '{shock_var}'. Available: {self.columns_}")
        j = self.columns_.index(shock_var)
        k = len(self.columns_)
        B_draws, Sigma_draws = self.sample_posterior(n_draws=n_draws, seed=seed)

        irf_draws = np.zeros((n_draws, horizon + 1, k), dtype=float)
        for s in range(n_draws):
            P = np.linalg.cholesky(Sigma_draws[s] + 1e-12 * np.eye(k))
            impact = P[:, j].copy()
            if shock_size is not None:
                impact = impact * (float(shock_size) / impact[j])
            phi = ma_coefficients(B_draws[s], self.lags, horizon)
            for h in range(horizon + 1):
                irf_draws[s, h] = phi[h] @ impact

        horizons = np.arange(horizon + 1)
        idx = pd.Index(horizons, name="quarter")
        mean_df, median_df, q_dfs = _summarize_draws(irf_draws, idx, self.columns_, quantiles)
        actual_size = float(shock_size) if shock_size is not None else float(mean_df.iloc[0, j])
        return IRFResult(
            horizons=horizons,
            variables=self.columns_,
            shock_variable=shock_var,
            shock_size=actual_size,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=irf_draws,
        )

    def conditional_forecast(
        self,
        conditions: Mapping[str, Sequence[Optional[float]]],
        steps: int = 8,
        n_draws: int = 1000,
        quantiles: Sequence[float] = (0.05, 0.16, 0.50, 0.84, 0.95),
        seed: int = 42,
    ) -> ConditionalForecastResult:
        """Compute Waggoner & Zha (1999) conditional forecasts given future paths for one or more variables."""
        assert self.history_ is not None and self.last_date_ is not None and self.B_post_ is not None
        idx = future_quarter_index(self.last_date_, steps)
        k = len(self.columns_)
        constraint_rows = _parse_conditions(conditions, self.columns_, steps)

        B_draws, Sigma_draws = self.sample_posterior(n_draws=n_draws, seed=seed)
        rng = np.random.default_rng(seed + 101)
        draws = np.zeros((n_draws, steps, k), dtype=float)

        for s in range(n_draws):
            shocks = _waggoner_zha_conditional_shocks(
                B=B_draws[s],
                Sigma=Sigma_draws[s],
                history=self.history_,
                lags=self.lags,
                steps=steps,
                constraint_rows=constraint_rows,
                rng=rng,
            )
            draws[s] = _iterate_var_with_shocks(B_draws[s], self.history_, self.lags, shocks)

        mean_df, median_df, q_dfs = _summarize_draws(draws, idx, self.columns_, quantiles)
        uncond_pt = _iterate_var_deterministic(self.B_post_, self.history_, self.lags, steps)
        uncond_df = pd.DataFrame(uncond_pt, index=idx, columns=self.columns_)

        cond_series = {}
        for var_name, path in conditions.items():
            padded = [np.nan] * steps
            for h_idx, val in enumerate(path[:steps]):
                padded[h_idx] = np.nan if val is None else float(val)
            cond_series[var_name] = pd.Series(padded, index=idx, name=var_name)

        return ConditionalForecastResult(
            index=idx,
            columns=self.columns_,
            mean=mean_df,
            median=median_df,
            quantiles=q_dfs,
            draws=draws,
            model_name=f"{self.name} (Conditional)",
            conditions=cond_series,
            unconditional_mean=uncond_df,
        )
