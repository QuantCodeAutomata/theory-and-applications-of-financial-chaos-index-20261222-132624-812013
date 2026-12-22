"""Experiment 4: univariate fractional integration of daily FCIX_t and VIX_t (Section 3.1).

ADF and KPSS tests, sample ACF up to 80 business days (Figures 8-9), periodogram PSD
in dB/Hz (Figures 10-11) and the extended local Whittle estimate of d with
m = |T|^0.65 (Abadir, Distaso and Giraitis, 2007).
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
from src.fractional import elw_estimate, power_spectral_density_db, sample_acf, unit_root_tests
from src.entropy import linear_self_entropy
from src.pipeline import daily_fcix, study_fcix_vix, study_panel

RESULTS = Path(__file__).resolve().parents[1] / "results"
PAPER_ACF = {"FCIX": config.EXP4_PAPER_ACF_FCIX, "VIX": config.EXP4_PAPER_ACF_VIX}


def analyse(series: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Unit-root tests, ELW estimate, ACF and PSD of one series."""
    tests = unit_root_tests(
        series, adf_regression=config.EXP4_ADF_REGRESSION, adf_autolag=config.EXP4_ADF_AUTOLAG,
        kpss_regression=config.EXP4_KPSS_REGRESSION,
    )
    elw = elw_estimate(series, exponent=config.EXP4_ELW_EXPONENT, bounds=config.EXP4_ELW_BOUNDS)
    acf_values = sample_acf(series, config.EXP4_ACF_LAGS)
    freqs, psd_db = power_spectral_density_db(series)
    return {**tests, "elw_d": elw["d"], "elw_se": elw["se"], "elw_m": elw["m"]}, acf_values, freqs, psd_db


def plot(acfs: dict[str, np.ndarray], spectra: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """ACF (Figures 8-9) and PSD (Figures 10-11) panels for both series."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, name in enumerate(("FCIX", "VIX")):
        ax = axes[0, col]
        lags = np.arange(acfs[name].size)
        ax.stem(lags, acfs[name], basefmt=" ", label="sample ACF")
        paper = PAPER_ACF[name]
        ax.scatter(list(paper), list(paper.values()), color="red", zorder=3, label="paper (read from figure)")
        ax.set(title=f"Sample ACF of daily {name}$_t$", xlabel="lag (business days)", ylabel="autocorrelation")
        ax.legend()
        ax = axes[1, col]
        freqs, psd = spectra[name]
        ax.plot(freqs[1:], psd[1:], lw=0.4, label="periodogram")
        ax.set(title=f"Power spectral density of daily {name}$_t$", xlabel="normalized frequency (x pi rad/sample)",
               ylabel="power/frequency (dB/Hz)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp4_acf_psd.png", dpi=130)
    plt.close(fig)


def run() -> pd.DataFrame:
    """Run Section 3.1 on the aligned daily (FCIX_t, VIX_t) and save the tables and figure."""
    frame, meta = study_fcix_vix()
    print({k: meta[k] for k in ("n_assets", "n_aligned", "aligned_first", "aligned_last")})
    rows, acfs, spectra = [], {}, {}
    for name in ("FCIX", "VIX"):
        stats, acf_values, freqs, psd = analyse(frame[name].to_numpy())
        acfs[name], spectra[name] = acf_values, (freqs, psd)
        low = freqs > 0
        row = {"series": name, "n_obs": int(len(frame)), "mean": float(frame[name].mean()),
               "max": float(frame[name].max()), **stats,
               "elw_d_paper": config.EXP4_PAPER_D[name],
               # Lowest nonzero Fourier frequency and the Nyquist end of the periodogram.
               "psd_db_lowest_freq": float(psd[low][0]), "psd_db_nyquist": float(psd[-1])}
        for lag, paper in PAPER_ACF[name].items():
            row[f"acf_{lag}"] = float(acf_values[lag])
            row[f"acf_{lag}_paper"] = paper
        rows.append(row)
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp4_long_memory.csv", index=False, float_format="%.6g")
    (RESULTS / "exp4_summary.json").write_text(json.dumps({"data": meta, "table": rows}, indent=2, default=str))
    plot(acfs, spectra)
    print(table.T.to_string())
    sizes = universe_size_sensitivity()
    print(sizes.to_string(index=False))
    return table


def universe_size_sensitivity() -> pd.DataFrame:
    """Persistence of the daily FCIX_t on random asset subsets of the study panel.

    For each subset size, FCIX_t is recomputed (Eqs. 2.36, 2.43) on
    ``config.EXP4_SUBSET_REPS`` random subsets and the ACF, ELW d and linear
    self-entropy (Section 3.3) are averaged; the full panel is the last row.
    """
    closes, _ = study_panel()
    columns = list(closes.columns)
    rng = np.random.default_rng(config.EXP4_SUBSET_SEED)
    rows = []
    for size in (*config.EXP4_SUBSET_SIZES, len(columns)):
        reps = 1 if size == len(columns) else config.EXP4_SUBSET_REPS
        stats = []
        for _ in range(reps):
            subset = columns if size == len(columns) else list(rng.choice(columns, size, replace=False))
            fcix, decomposition = daily_fcix(closes[subset], config.FCIX_LAG)
            x = fcix.to_numpy()
            acf_values = sample_acf(x, config.EXP4_ACF_LAGS)
            stats.append({
                "rel_error_pct": 100 * decomposition["rel_error"], "mean_1e3": 1e3 * x.mean(),
                **{f"acf_{lag}": acf_values[lag] for lag in config.EXP4_PAPER_ACF_FCIX},
                "elw_d": elw_estimate(x, exponent=config.EXP4_ELW_EXPONENT, bounds=config.EXP4_ELW_BOUNDS)["d"],
                "self_entropy": linear_self_entropy(x, p_max=config.EXP6_SE_P_MAX)["self_entropy"],
            })
        rows.append({"n_assets": size, "n_subsets": reps, **pd.DataFrame(stats).mean().to_dict()})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "exp4_universe_size.csv", index=False, float_format="%.6g")
    return table


if __name__ == "__main__":
    run()
