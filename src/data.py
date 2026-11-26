"""FRED data ingestion, local caching, and quarterly US macro panel construction."""

from __future__ import annotations

import io
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# Canonical US macroeconomic series from FRED
FRED_SERIES: Dict[str, Dict[str, str]] = {
    "GDPC1": {
        "name": "Real Gross Domestic Product",
        "frequency": "quarterly",
        "units": "Billions of Chained 2017 Dollars (SAAR)",
    },
    "A008RL1Q225SBEA": {
        "name": "Real Private Nonresidential Fixed Investment Growth (Business CapEx)",
        "frequency": "quarterly",
        "units": "Percent Change from Preceding Period (SAAR)",
    },
    "PCEPILFE": {
        "name": "Core PCE Price Index (Excl. Food & Energy)",
        "frequency": "monthly",
        "units": "Index 2017=100 (SA)",
    },
    "CPIAUCSL": {
        "name": "Consumer Price Index for All Urban Consumers",
        "frequency": "monthly",
        "units": "Index 1982-1984=100 (SA)",
    },
    "UNRATE": {
        "name": "Civilian Unemployment Rate",
        "frequency": "monthly",
        "units": "Percent (SA)",
    },
    "FEDFUNDS": {
        "name": "Federal Funds Effective Rate",
        "frequency": "monthly",
        "units": "Percent",
    },
    "GS10": {
        "name": "10-Year Treasury Constant Maturity Yield",
        "frequency": "monthly",
        "units": "Percent",
    },
    "USREC": {
        "name": "NBER US Recession Indicator",
        "frequency": "monthly",
        "units": "Binary (0/1)",
    },
}

# Variable metadata for modeling and plotting (CEE recursive Cholesky ordering)
CORE_VARIABLES: Tuple[str, ...] = (
    "gdp_growth",
    "capex_growth",
    "core_pce_inflation",
    "unemployment",
    "fed_funds",
    "term_spread",
)

VARIABLE_LABELS: Dict[str, str] = {
    "gdp_growth": "Real GDP Growth (% QoQ SAAR)",
    "capex_growth": "Business CapEx Growth (% QoQ SAAR)",
    "core_pce_inflation": "Core PCE Inflation (% QoQ SAAR)",
    "unemployment": "Unemployment Rate (%)",
    "fed_funds": "Federal Funds Rate (%)",
    "term_spread": "10Y - Fed Funds Spread (pp)",
}

VARIABLE_SHORT_LABELS: Dict[str, str] = {
    "gdp_growth": "Real GDP Growth",
    "capex_growth": "Business CapEx Growth",
    "core_pce_inflation": "Core PCE Inflation",
    "unemployment": "Unemployment Rate",
    "fed_funds": "Fed Funds Rate",
    "term_spread": "10Y-FF Term Spread",
}

VARIABLE_UNITS: Dict[str, str] = {
    "gdp_growth": "% SAAR",
    "capex_growth": "% SAAR",
    "core_pce_inflation": "% SAAR",
    "unemployment": "%",
    "fed_funds": "%",
    "term_spread": "pp",
}


def _download_url_bytes(url: str, timeout: int = 30, retries: int = 2) -> bytes:
    """Download raw bytes from FRED, preferring curl (HTTP/2) with urllib fallback."""
    last_err: Optional[Exception] = None
    curl_bin = shutil.which("curl")

    for attempt in range(retries + 1):
        try:
            if curl_bin:
                proc = subprocess.run(
                    [curl_bin, "-fsSL", "--max-time", str(timeout), url],
                    capture_output=True,
                    check=True,
                )
                if proc.stdout:
                    return proc.stdout
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "us-macro-forecast/1.0",
                    "Accept": "text/csv,application/csv,*/*",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # pragma: no cover - network path
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def fetch_fred_series(
    series_id: str,
    cache_dir: Path | str = "data/raw",
    refresh: bool = False,
    timeout: int = 30,
) -> pd.Series:
    """Download a single FRED series via its public CSV endpoint and cache locally.

    Parameters
    ----------
    series_id : str
        FRED series identifier (e.g., 'GDPC1', 'UNRATE').
    cache_dir : Path or str
        Directory for cached raw CSV files.
    refresh : bool
        If True, re-download from FRED even if a cached file exists.
    timeout : int
        HTTP request timeout in seconds.

    Returns
    -------
    pd.Series
        Time series indexed by pandas.DatetimeIndex with float values.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    csv_file = cache_path / f"{series_id}.csv"

    if csv_file.exists() and not refresh:
        df = pd.read_csv(csv_file)
    else:
        url = FRED_CSV_URL.format(series_id=series_id)
        raw_bytes = _download_url_bytes(url, timeout=timeout)
        csv_file.write_bytes(raw_bytes)
        df = pd.read_csv(io.BytesIO(raw_bytes))

    # FRED CSVs use either DATE or observation_date as first column
    date_col = df.columns[0]
    val_col = df.columns[1]
    series = pd.to_numeric(df[val_col], errors="coerce")
    series.index = pd.to_datetime(df[date_col])
    series.name = series_id
    return series.dropna().sort_index()


def fetch_all_fred_series(
    series_ids: Iterable[str] = FRED_SERIES.keys(),
    cache_dir: Path | str = "data/raw",
    refresh: bool = False,
) -> Dict[str, pd.Series]:
    """Fetch and cache multiple FRED series."""
    return {
        sid: fetch_fred_series(sid, cache_dir=cache_dir, refresh=refresh)
        for sid in series_ids
    }


def _to_quarterly_mean(series: pd.Series) -> pd.Series:
    """Resample a monthly or quarterly series to quarterly means (quarter-end index).

    For monthly series, the trailing (most recent) quarter must contain all 3 monthly
    observations so an in-progress quarter does not distort quarterly rates. Completed
    interior quarters accept >= 2 observations (e.g., if a single monthly BLS release
    was skipped due to a government shutdown, such as October 2025 for UNRATE).
    """
    inferred = pd.infer_freq(series.index)
    # Check median spacing in days to distinguish monthly (~30d) vs quarterly (~90d)
    median_days = series.index.to_series().diff().dt.days.median()
    if inferred and inferred.startswith("Q") or (median_days is not None and median_days > 60):
        q = series.resample("QE").mean()
        return q.dropna()

    grouped = series.resample("QE")
    counts = grouped.count()
    means = grouped.mean()
    if counts.empty:
        return means.dropna()

    # Interior quarters: require >= 2 months; final quarter: require all 3 months
    is_last = pd.Series(False, index=counts.index)
    is_last.iloc[-1] = True
    valid = ((~is_last) & (counts >= 2)) | (is_last & (counts == 3))
    return means[valid].dropna()


def annualized_qoq_pct(level_series: pd.Series) -> pd.Series:
    """Compute BEA-style annualized quarter-over-quarter percent change: ((x_t/x_{t-1})^4 - 1)*100."""
    return ((level_series / level_series.shift(1)) ** 4 - 1.0) * 100.0


def build_quarterly_panel(
    raw_series: Dict[str, pd.Series],
    start_date: Optional[str] = "1960-01-01",
    end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Construct the aligned quarterly modeling panel, recession indicator, and raw levels.

    Returns
    -------
    panel : pd.DataFrame
        Clean quarterly DataFrame with columns CORE_VARIABLES indexed by quarter-end dates.
    recession : pd.Series
        Quarterly NBER recession indicator (1 if any month in the quarter is in recession).
    levels : pd.DataFrame
        Quarterly levels of key series (GDPC1, PCEPILFE, CPIAUCSL, UNRATE, FEDFUNDS, GS10)
        and YoY inflation rates for reference/reporting.
    """
    gdp_q = _to_quarterly_mean(raw_series["GDPC1"])
    capex_growth_q = _to_quarterly_mean(raw_series["A008RL1Q225SBEA"])
    pce_q = _to_quarterly_mean(raw_series["PCEPILFE"])
    unrate_q = _to_quarterly_mean(raw_series["UNRATE"])
    ff_q = _to_quarterly_mean(raw_series["FEDFUNDS"])
    gs10_q = _to_quarterly_mean(raw_series["GS10"])

    panel = pd.DataFrame(
        {
            "gdp_growth": annualized_qoq_pct(gdp_q),
            "capex_growth": capex_growth_q,
            "core_pce_inflation": annualized_qoq_pct(pce_q),
            "unemployment": unrate_q,
            "fed_funds": ff_q,
            "term_spread": gs10_q - ff_q,
        }
    ).dropna()

    if start_date is not None:
        panel = panel.loc[panel.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        panel = panel.loc[panel.index <= pd.Timestamp(end_date)]

    panel = panel[list(CORE_VARIABLES)].copy()

    # Verify strict quarterly continuity (no missing interior quarters that would misalign lags)
    expected_idx = pd.date_range(start=panel.index.min(), end=panel.index.max(), freq="QE")
    missing_q = expected_idx.difference(panel.index)
    if len(missing_q) > 0:
        missing_str = ", ".join(str(d.to_period("Q")) for d in missing_q)
        raise ValueError(f"Quarterly panel has missing interior quarters: {missing_str}")
    panel.index.freq = "QE"

    # Quarterly NBER recession flag
    if "USREC" in raw_series:
        rec_q = raw_series["USREC"].resample("QE").max().reindex(panel.index).fillna(0.0)
    else:
        rec_q = pd.Series(0.0, index=panel.index, name="USREC")
    rec_q.name = "recession"

    # Reference levels & YoY rates
    capex_q_factor = (1.0 + capex_growth_q / 100.0) ** 0.25
    capex_yoy = (capex_q_factor.rolling(4).apply(np.prod, raw=True) - 1.0) * 100.0
    levels_dict = {
        "GDPC1": gdp_q,
        "A008RL1Q225SBEA": capex_growth_q,
        "PCEPILFE": pce_q,
        "UNRATE": unrate_q,
        "FEDFUNDS": ff_q,
        "GS10": gs10_q,
        "gdp_yoy": gdp_q.pct_change(4) * 100.0,
        "capex_yoy": capex_yoy,
        "core_pce_yoy": pce_q.pct_change(4) * 100.0,
    }
    if "CPIAUCSL" in raw_series:
        cpi_q = _to_quarterly_mean(raw_series["CPIAUCSL"])
        levels_dict["CPIAUCSL"] = cpi_q
        levels_dict["cpi_yoy"] = cpi_q.pct_change(4) * 100.0

    levels = pd.DataFrame(levels_dict).reindex(panel.index)

    return panel, rec_q, levels


def load_quarterly_dataset(
    data_dir: Path | str = "data",
    start_date: Optional[str] = "1960-01-01",
    end_date: Optional[str] = None,
    refresh: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Fetch (or load from cache) FRED series and return the quarterly modeling panel.

    Also saves the processed panel to ``<data_dir>/quarterly_panel.csv``.
    """
    data_path = Path(data_dir)
    raw = fetch_all_fred_series(cache_dir=data_path / "raw", refresh=refresh)
    panel, recession, levels = build_quarterly_panel(
        raw, start_date=start_date, end_date=end_date
    )
    data_path.mkdir(parents=True, exist_ok=True)
    panel.to_csv(data_path / "quarterly_panel.csv")
    return panel, recession, levels
