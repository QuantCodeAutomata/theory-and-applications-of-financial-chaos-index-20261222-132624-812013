"""Experiment 2: RPCT construction, rank-1 consensus and the constitution-criterion lag (Example 2, Figures 2-4).

Run: python -m exp.exp2_lag_selection
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_study_panel
from src import config
from src.entropy import approximate_entropy
from src.pipeline import daily_fcix

RESULTS = Path(__file__).resolve().parents[1] / "results"


def lag_statistics(closes: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """epsilon(l), psi_bar(l) and the ApEn regularity measure for every lag l."""
    rows = []
    for lag in lags:
        psi, dec = daily_fcix(closes, lag)
        rows.append({
            "lag": lag,
            "n_assets": dec["n_assets"],
            "n_times": dec["n_times"],
            "rel_error_pct": 100.0 * dec["rel_error"],
            "psi_bar_1e3": 1e3 * float(psi.mean()),
            "apen": approximate_entropy(psi.to_numpy(), m=config.APEN_M, r_factor=config.APEN_R_FACTOR),
            "cpd_iterations": dec["n_iter"],
            "cpd_converged": dec["converged"],
            "share_psi_negative": float((psi < 0).mean()),
        })
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table["paper_rel_error_pct"] = config.EXP2_PAPER_EPS[: len(table)]
    table["paper_psi_bar_1e3"] = config.EXP2_PAPER_PSIBAR[: len(table)]
    table["paper_apen"] = config.EXP2_PAPER_APEN[: len(table)]
    # Scaling laws of Example 2: epsilon(l) ~ epsilon(1) sqrt(l), psi_bar(l) ~ psi_bar(1) l.
    first = table.iloc[0]
    table["eps_sqrt_law"] = first["rel_error_pct"] * np.sqrt(table["lag"])
    table["psi_bar_linear_law"] = first["psi_bar_1e3"] * table["lag"]
    return table


def scaling_exponents(table: pd.DataFrame) -> dict[str, float]:
    """Log-log slopes of epsilon(l) and psi_bar(l) on l (paper: 1/2 and 1)."""
    log_l = np.log(table["lag"].to_numpy(dtype=float))
    out = {
        "eps_exponent": float(np.polyfit(log_l, np.log(table["rel_error_pct"]), 1)[0]),
        "eps_exponent_paper": float(np.polyfit(log_l, np.log(table["paper_rel_error_pct"]), 1)[0]),
    }
    if (table["psi_bar_1e3"] > 0).all():
        out["psi_bar_exponent"] = float(np.polyfit(log_l, np.log(table["psi_bar_1e3"]), 1)[0])
    out["psi_bar_exponent_paper"] = float(np.polyfit(log_l, np.log(table["paper_psi_bar_1e3"]), 1)[0])
    out["argmin_psi_bar_lag"] = int(table.loc[table["psi_bar_1e3"].idxmin(), "lag"])
    out["argmax_apen_lag"] = int(table.loc[table["apen"].idxmax(), "lag"])
    out["apen_monotone_decreasing"] = bool(np.all(np.diff(table["apen"]) < 0))
    return out


def plot(table: pd.DataFrame) -> None:
    """Figures 2-4: epsilon(l), psi_bar(l) and ApEn against l, with the paper's values."""
    specs = [
        ("rel_error_pct", "paper_rel_error_pct", "relative error ε(l) [%]", "Figure 2"),
        ("psi_bar_1e3", "paper_psi_bar_1e3", "average inconsistency ψ̄(l) [×1e-3]", "Figure 3"),
        ("apen", "paper_apen", "regularity measure ApEn of ψ(t)", "Figure 4"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (ours, paper, label, fig_ref) in zip(axes, specs):
        ax.plot(table["lag"], table[ours], "o-", label="replication")
        ax.plot(table["lag"], table[paper], "x--", label=f"paper ({fig_ref})")
        ax.set_xlabel("lag l [business days]")
        ax.set_ylabel(label)
        ax.set_title(label.split(" [")[0])
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_lag_selection.png", dpi=120)
    plt.close(fig)


def run() -> pd.DataFrame:
    """Load the panel, evaluate every lag and save the tables and figure."""
    start = time.time()
    closes, meta = load_study_panel(
        config.SP500_MEMBERSHIP_URL, config.SAMPLE_START, config.SAMPLE_END,
        adjust_dividends=config.ADJUST_DIVIDENDS, price_decimals=config.PRICE_DECIMALS,
    )
    print({k: meta[k] for k in ("n_candidates", "n_loaded", "n_complete", "n_dates", "first_date", "last_date")})
    table = lag_statistics(closes, config.EXP2_LAGS)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp2_lag_statistics.csv", index=False, float_format="%.6f")
    summary = scaling_exponents(table)
    summary["runtime_sec"] = time.time() - start
    (RESULTS / "exp2_summary.json").write_text(json.dumps(summary, indent=2))
    plot(table)
    print(table.to_string(index=False))
    print(summary)
    return table


if __name__ == "__main__":
    run()
