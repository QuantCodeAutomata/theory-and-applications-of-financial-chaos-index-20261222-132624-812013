"""Shared steps from the adjusted-close panel to the daily FCIX and the (FCIX, VIX) pair.

All experiments on market data call these functions, so the RPCT, its rank-1
consensus (Eq. 2.36) and FCIX (Eq. 2.43) are computed in one place.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_study_panel, load_vix
from src import config
from src.rpct import fcix_from_returns, gross_returns


def daily_fcix(closes: pd.DataFrame, lag: int = config.FCIX_LAG) -> tuple[pd.Series, dict]:
    """Daily FCIX_t = psi(t) of the lag-``lag`` RPCT (Definition 7, Eq. 2.43).

    Returns the series (indexed by the date of C^(t)) and the decomposition output,
    extended with N and |T|.
    """
    returns = gross_returns(closes, lag)
    fcix, decomposition = fcix_from_returns(
        returns, max_iter=config.CPD_MAX_ITER, tol=config.CPD_TOL
    )
    decomposition = {**decomposition, "n_assets": int(returns.shape[1]), "n_times": int(returns.shape[0])}
    return fcix, decomposition


def align_fcix_vix(fcix: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Columns FCIX and VIX on the trading days present in both series (Section 3)."""
    if not isinstance(fcix.index, pd.DatetimeIndex) or not isinstance(vix.index, pd.DatetimeIndex):
        raise TypeError("both series need a DatetimeIndex")
    frame = pd.concat({"FCIX": fcix, "VIX": vix}, axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("FCIX and VIX share no dates")
    assert np.all(frame["VIX"] > 0), "VIX must be positive"
    return frame


def study_panel() -> tuple[pd.DataFrame, dict]:
    """Adjusted-close panel of the Example 2 universe with the configured data rules."""
    return load_study_panel(
        config.SP500_MEMBERSHIP_URL, config.SAMPLE_START, config.SAMPLE_END,
        adjust_dividends=config.ADJUST_DIVIDENDS, price_decimals=config.PRICE_DECIMALS,
        max_daily_ratio=config.MAX_DAILY_CLOSE_RATIO,
    )


def panel_source_counts(panel_meta: dict, tickers: list[str]) -> dict[str, int]:
    """Number of panel tickers per ``ticker_details`` data source of the bar load."""
    source = {d["ticker"]: str(d.get("data_source")) for d in panel_meta["ticker_details"] if not d.get("error")}
    missing = [t for t in tickers if t not in source]
    if missing:
        raise KeyError(f"no ticker_details for {missing[:5]}")
    return {s: int(n) for s, n in pd.Series([source[t] for t in tickers]).value_counts().items()}


def study_fcix(use_cache: bool = True) -> tuple[pd.Series, dict]:
    """Daily lag-1 FCIX of the study panel and its metadata (panel counts, CPD output).

    The series is cached outside the repository (``config.CACHE_ROOT``) so that the
    experiments of Section 3 share one computation.
    """
    cache = Path(config.CACHE_ROOT)
    series_path, meta_path = cache / "fcix_daily.csv", cache / "fcix_daily_meta.json"
    if use_cache and series_path.exists() and meta_path.exists():
        fcix = pd.read_csv(series_path, index_col=0, parse_dates=True).iloc[:, 0].rename("FCIX")
        return fcix, json.loads(meta_path.read_text())
    closes, panel_meta = study_panel()
    fcix, dec = daily_fcix(closes, config.FCIX_LAG)
    meta = {
        **{k: panel_meta[k] for k in ("n_candidates", "n_loaded", "n_complete", "n_assets", "n_dates",
                                      "first_date", "last_date", "jump_excluded")},
        **{k: v for k, v in dec.items() if np.isscalar(v)},
        "n_failed_requests": int(len(panel_meta["failed"])),
        "panel_data_source_counts": panel_source_counts(panel_meta, list(closes.columns)),
    }
    cache.mkdir(parents=True, exist_ok=True)
    fcix.rename("FCIX").to_csv(series_path)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return fcix.rename("FCIX"), meta


def study_fcix_vix(use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Aligned daily (FCIX_t, VIX_t) over the sample of Section 3, with the FCIX metadata."""
    fcix, meta = study_fcix(use_cache)
    vix = load_vix(config.SAMPLE_START, config.SAMPLE_END)
    frame = align_fcix_vix(fcix, vix)
    meta = {**meta, "n_aligned": int(len(frame)), "aligned_first": str(frame.index[0].date()),
            "aligned_last": str(frame.index[-1].date())}
    return frame, meta
