"""Experiment 3: daily and monthly FCIX and kernel change-point segmentation (Sections 2.3-2.4, Figures 5-6).

Run: python -m exp.exp3_fcix_segmentation
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.changepoint import kernel_segmentation
from src.pipeline import study_fcix
from src.rpct import monthly_mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def crisis_peaks(monthly: pd.Series) -> pd.DataFrame:
    """Largest monthly FCIX inside each crisis window of Figure 5, with the paper's level."""
    rows = []
    for event, (lo, hi), paper in config.EXP3_CRISES:
        window = monthly.loc[pd.Period(lo, "M"):pd.Period(hi, "M")]
        rows.append({
            "event": event,
            "window": f"{lo}..{hi}",
            "peak_month": str(window.idxmax()),
            "peak_fcix_1e3": 1e3 * float(window.max()),
            "peak_rank_among_months": int((monthly > window.max()).sum() + 1),
            "paper_peak_1e3": paper,
        })
    return pd.DataFrame(rows)


def regimes(monthly: pd.Series, breakpoints: list[int]) -> pd.DataFrame:
    """One row per segment: first and last month, length and mean FCIX."""
    starts = [0] + breakpoints[:-1]
    rows = []
    for k, (a, b) in enumerate(zip(starts, breakpoints), start=1):
        seg = monthly.iloc[a:b]
        rows.append({
            "regime": k,
            "first_month": str(seg.index[0]),
            "last_month": str(seg.index[-1]),
            "n_months": int(b - a),
            "mean_fcix_1e3": 1e3 * float(seg.mean()),
            "paper_regime": config.EXP3_PAPER_REGIMES[k - 1] if k <= len(config.EXP3_PAPER_REGIMES) else "",
        })
    return pd.DataFrame(rows)


def plot(daily: pd.Series, monthly: pd.Series, breakpoints: list[int]) -> None:
    """Figure 5 (daily and monthly FCIX) and Figure 6 (segmented monthly FCIX)."""
    month_ts = monthly.index.to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(daily.index, 1e3 * daily, lw=0.4, label="daily FCIX")
    axes[0].plot(month_ts, 1e3 * monthly, lw=1.2, color="k", label="monthly FCIX")
    axes[0].set_ylabel("FCIX [×1e-3]")
    axes[0].set_title("Financial Chaos Index, lag-1 RPCT (cf. Figure 5)")
    axes[0].legend()
    starts = [0] + breakpoints[:-1]
    colors = ["#dbe9f6", "#fde0c5"]
    for k, (a, b) in enumerate(zip(starts, breakpoints)):
        axes[1].axvspan(month_ts[a], month_ts[b - 1], color=colors[k % 2], alpha=0.9)
    axes[1].plot(month_ts, 1e3 * monthly, color="k", lw=1.0, label="monthly FCIX")
    axes[1].set_ylabel("monthly FCIX [×1e-3]")
    axes[1].set_xlabel("date")
    axes[1].set_title(f"Gaussian-kernel segmentation, K* = {len(breakpoints) - 1} change points (cf. Figure 6)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_fcix_segmentation.png", dpi=120)
    plt.close(fig)


def run() -> dict:
    """Compute FCIX, the crisis peaks and the K*-change-point segmentation."""
    daily, dec = study_fcix()
    monthly = monthly_mean(daily)
    seg = kernel_segmentation(
        monthly.to_numpy(), n_bkps=config.EXP3_N_BKPS, gamma=config.EXP3_GAMMA, min_size=config.EXP3_MIN_SIZE
    )
    RESULTS.mkdir(exist_ok=True)
    peaks = crisis_peaks(monthly)
    peaks.to_csv(RESULTS / "exp3_crisis_peaks.csv", index=False, float_format="%.4f")
    reg = regimes(monthly, seg["breakpoints"])
    reg.to_csv(RESULTS / "exp3_regimes.csv", index=False, float_format="%.4f")
    summary = {
        "n_assets": dec["n_assets"],
        "n_complete_before_jump_filter": dec["n_complete"],
        "jump_excluded": dec["jump_excluded"],
        "n_membership_candidates": dec["n_candidates"],
        "n_loaded": dec["n_loaded"],
        "n_failed_requests": dec["n_failed_requests"],
        "panel_data_source_counts": dec["panel_data_source_counts"],
        "n_daily": int(len(daily)),
        "n_monthly": int(len(monthly)),
        "first_date": str(daily.index[0].date()),
        "last_date": str(daily.index[-1].date()),
        "cpd_rel_error": dec["rel_error"],
        "daily_fcix_mean": float(daily.mean()),
        "daily_fcix_max": float(daily.max()),
        "daily_fcix_max_date": str(daily.idxmax().date()),
        "monthly_fcix_max_month": str(monthly.idxmax()),
        "kernel_gamma": seg["gamma"],
        "segmentation_cost": seg["cost"],
        "change_point_months": [str(monthly.index[b]) for b in seg["breakpoints"][:-1]],
    }
    (RESULTS / "exp3_summary.json").write_text(json.dumps(summary, indent=2))
    plot(daily, monthly, seg["breakpoints"])
    print(peaks.to_string(index=False))
    print(reg.to_string(index=False))
    print(summary)
    return summary


if __name__ == "__main__":
    run()
