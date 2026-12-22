"""Integration tests of the experiment workflows (exp/) on a reduced real-data slice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exp.exp2_lag_selection import lag_statistics
from exp.exp3_fcix_segmentation import regimes
from exp.exp4_long_memory import analyse
from exp.exp6_information_dynamics import information_flows, stability_table
from src.changepoint import kernel_segmentation
from src.fcvar import simulate_trace_pvalue
from src.pipeline import align_fcix_vix, daily_fcix
from src.rpct import monthly_mean


def test_stability_table_reports_source_at_nontrivial_point() -> None:
    """Paper Section 3.3 parameters: (F1, V1) = (0.006, 75.954) has two unstable directions."""
    p = {"alpha": 0.005, "beta": 0.022, "gamma": 0.678, "delta": 1.671, "theta": 0.160}
    table = stability_table(p)
    row = table[(table["point"] == "(F1,V1)") & (table["jacobian"] == "derived")].iloc[0]
    assert row["F"] == pytest.approx(0.005 / 0.838, rel=1e-9)
    assert row["V"] == pytest.approx(1.671 / 0.022, rel=1e-9)
    assert row["dim_unstable"] == 2 and row["dim_stable"] == 0
    origin = table[(table["point"] == "(0,0)") & (table["jacobian"] == "derived")].iloc[0]
    assert origin["dim_stable"] == 2


def test_simulated_trace_pvalue_is_chi2_like_for_small_b() -> None:
    """For b < 1/2 the LR trace statistic is asymptotically chi^2(q^2) (Johansen-Nielsen 2012)."""
    p_crit = simulate_trace_pvalue(3.841, q=1, d=0.3, b=0.3, n_obs=1000, n_sim=400, seed=1,
                                   r_constant=False, unr_constant=False)
    assert 0.02 < p_crit < 0.10
    assert simulate_trace_pvalue(500.0, q=1, d=0.6, b=0.6, n_obs=1000, n_sim=200, seed=1) == 0.0


@pytest.mark.market_data
def test_fcix_on_real_slice_is_small_positive_and_peaks_in_2008(market_slice) -> None:
    closes, _ = market_slice
    fcix, dec = daily_fcix(closes, 1)
    assert dec["n_assets"] == closes.shape[1] and dec["n_times"] == len(closes) - 1
    assert fcix.index[0] == closes.index[1]  # r(t) = C(t)/C(t-1): first FCIX date is the second price date
    assert 0 < dec["rel_error"] < 0.2
    monthly = monthly_mean(fcix)
    assert monthly.idxmax().year in (2008, 2009)


@pytest.mark.market_data
def test_lag_statistics_grow_with_lag_on_real_slice(market_slice) -> None:
    closes, _ = market_slice
    table = lag_statistics(closes, (1, 4))
    assert table["rel_error_pct"].iloc[1] > table["rel_error_pct"].iloc[0]
    assert table["psi_bar_1e3"].iloc[1] > table["psi_bar_1e3"].iloc[0]
    assert (table["n_times"] == len(closes) - table["lag"]).all()


@pytest.mark.market_data
def test_segmentation_and_long_memory_on_real_slice(market_slice) -> None:
    closes, vix = market_slice
    fcix, _ = daily_fcix(closes, 1)
    monthly = monthly_mean(fcix)
    seg = kernel_segmentation(monthly.to_numpy(), n_bkps=2)
    table = regimes(monthly, list(seg["breakpoints"]))
    assert table["n_months"].sum() == len(monthly)
    frame = align_fcix_vix(fcix, vix)
    assert list(frame.columns) == ["FCIX", "VIX"] and frame.notna().all().all()
    stats, acf_values, _, _ = analyse(frame["VIX"].to_numpy())
    assert acf_values[1] > 0.8 and stats["elw_d"] > 0.5
    flows = information_flows(frame["FCIX"].to_numpy(), frame["VIX"].to_numpy())
    assert all(np.isfinite(v) for v in flows.values())
    assert flows["alpha"] >= 0 and flows["beta"] >= 0
