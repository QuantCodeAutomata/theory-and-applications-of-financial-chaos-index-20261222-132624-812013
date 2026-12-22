"""Shared steps from the adjusted-close panel to the daily FCIX and the (FCIX, VIX) pair.

All experiments on market data call these functions, so the RPCT, its rank-1
consensus (Eq. 2.36) and FCIX (Eq. 2.43) are computed in one place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
