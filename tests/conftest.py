"""Shared fixtures: a reduced real-data slice loaded once per session and cached."""

from __future__ import annotations

import os

import pandas as pd
import pytest
from dotenv import load_dotenv

from data.data_loader import load_ohlcv, load_vix

SLICE_TICKERS = ["AAPL", "MSFT", "IBM", "KO", "PG", "XOM", "JNJ", "GE"]  # long-lived S&P 500 members
SLICE_START, SLICE_END = "2007-01-01", "2009-12-31"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: tests that load a reduced slice of real market data")


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> tuple[pd.DataFrame, pd.Series]:
    """Adjusted closes (date x ticker) of a few S&P 500 names and VIX, 2007-2009."""
    load_dotenv()
    if not os.environ.get("DATALOADER_API_KEY") or not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    cache = request.config.cache.mkdir("fcix_market_slice")
    closes_path, vix_path = cache / "closes.csv", cache / "vix.csv"
    if closes_path.exists() and vix_path.exists():
        closes = pd.read_csv(closes_path, index_col=0, parse_dates=True)
        vix = pd.read_csv(vix_path, index_col=0, parse_dates=True).iloc[:, 0]
        return closes, vix.rename("VIX")
    bars, _ = load_ohlcv(SLICE_TICKERS, SLICE_START, SLICE_END, price_decimals=8,
                         identity_date=SLICE_END, use_cache=False)
    closes = bars.pivot(index="date", columns="ticker", values="close").dropna()
    vix = load_vix(SLICE_START, SLICE_END, use_cache=False)
    closes.to_csv(closes_path)
    vix.to_csv(vix_path)
    return closes, vix
