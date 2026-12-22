"""Experiment 5: fractional cointegration and orthogonalized impulse responses (Section 3.2).

Bivariate X_t = (FCIX_t, VIX_t)': cross-correlation (Figure 13), FCVAR lag-order
selection by AIC/BIC/HQC, LR trace tests of the cointegration rank (Table 1), ML
estimates of the FCVAR(7) with rank 1 (Eq. 3.3), the equilibrium error with
3-sigma bands (Figure 12), the Cholesky factor of Sigma and 80-day orthogonalized
impulse responses (Eqs. 3.4-3.5, Figures 14-15) and their approximate entropy.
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
from src.entropy import approximate_entropy
from src.fcvar import equilibrium_error, fcvar_estimate, fcvar_profile, lag_selection, orthogonalized_irf, rank_tests
from src.fractional import cross_correlation
from src.pipeline import study_fcix_vix

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = ("FCIX", "VIX")
# Figures 14-15 label the path with a non-zero value at t_0 (in VIX units) "VIX -> FCIX";
# with the ordering (FCIX, VIX) that path is irf[:, VIX, FCIX], so the paper's labels
# name the pair (response, impulse) in the opposite order to irf[h, i, j].
PAPER_LABEL = {(1, 0): "VIX->FCIX", (0, 1): "FCIX->VIX"}


def irf_table(irf: np.ndarray) -> pd.DataFrame:
    """Aggregate description of the two cross responses: irf[h, i, j] = response of i to shock j."""
    rows = []
    for (i, j) in ((1, 0), (0, 1)):
        path = irf[:, i, j]
        rows.append({
            "impulse": NAMES[j], "response": NAMES[i], "paper_label": PAPER_LABEL[(i, j)],
            "h0": path[0], "h5": path[5], "h10": path[10], "h80": path[-1],
            "peak_horizon": int(np.argmax(np.abs(path))), "peak_value": float(path[np.argmax(np.abs(path))]),
            "apen": approximate_entropy(path, m=config.APEN_M, r_factor=config.APEN_R_FACTOR),
        })
    return pd.DataFrame(rows)


def plot(x: np.ndarray, dates: pd.DatetimeIndex, lags: np.ndarray, xcf: np.ndarray,
         eq: np.ndarray, irf: np.ndarray) -> None:
    """Figures 12-15: standardized series, XCF, equilibrium error with 3-sigma bands, OIRFs."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    ax = axes[0, 0]
    ax.plot(dates, z[:, 0], lw=0.4, label="FCIX$_t$ (standardized)")
    ax.plot(dates, z[:, 1], lw=0.4, label="VIX$_t$ (standardized)")
    ax.set(title="Standardized daily FCIX$_t$ and VIX$_t$", xlabel="date", ylabel="z-score")
    ax.legend()
    ax = axes[0, 1]
    ax.stem(lags, xcf, basefmt=" ")
    ax.set(title="Sample cross-correlation FCIX$_{t+k}$ vs VIX$_t$", xlabel="lag k (business days)", ylabel="XCF")
    ax = axes[1, 0]
    sd = eq.std()
    ax.plot(dates, eq, lw=0.4, label=r"$\hat\beta' X_t + \hat\rho$")
    for s in (-3, 3):
        ax.axhline(eq.mean() + s * sd, color="red", ls="--", lw=0.8, label="3-sigma band" if s > 0 else None)
    ax.set(title="Long-run equilibrium error", xlabel="date", ylabel="value")
    ax.legend()
    axes[1, 1].axis("off")
    for col, (i, j) in enumerate(((1, 0), (0, 1))):
        ax = axes[2, col]
        ax.plot(np.arange(irf.shape[0]), irf[:, i, j], marker=".", label=f"{NAMES[i]} response")
        ax.set(title=f"OIRF: impulse in {NAMES[j]}, response of {NAMES[i]}", xlabel="horizon (business days)",
               ylabel="response")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp5_fcvar.png", dpi=130)
    plt.close(fig)


def run() -> dict:
    """Run Section 3.2 and save the tables, the summary and the figure."""
    frame, meta = study_fcix_vix()
    x = frame[list(NAMES)].to_numpy()
    print({k: meta[k] for k in ("n_assets", "n_aligned", "aligned_first", "aligned_last")})
    RESULTS.mkdir(exist_ok=True)
    lags, xcf = cross_correlation(x[:, 0], x[:, 1], config.EXP5_XCF_LAGS)

    ic = lag_selection(x, config.EXP5_P_MAX, grid_step=config.EXP5_DB_GRID_STEP)
    ic.to_csv(RESULTS / "exp5_lag_selection.csv", index=False, float_format="%.6f")
    selected = {c: int(ic.loc[ic[c].idxmin(), "k"]) for c in ("AIC", "BIC", "HQC")}
    print(ic.to_string(), "\nselected:", selected)

    ranks = rank_tests(x, config.EXP5_P, grid_step=config.EXP5_DB_GRID_STEP)
    ranks["loglik_paper"] = list(config.EXP5_PAPER_LOGLIK)
    ranks["LR_paper"] = list(config.EXP5_PAPER_LR) + [np.nan]
    ranks.to_csv(RESULTS / "exp5_rank_tests.csv", index=False, float_format="%.6f")
    print(ranks.to_string())

    est = fcvar_estimate(x, config.EXP5_P, config.EXP5_RANK, grid_step=config.EXP5_DB_GRID_STEP)
    chol = np.linalg.cholesky(est["Sigma"])
    eq = equilibrium_error(x, est["beta"], est["rho"])[:, 0]
    irf = orthogonalized_irf(est, config.EXP5_IRF_HORIZON)
    irfs = irf_table(irf)
    irfs.to_csv(RESULTS / "exp5_oirf.csv", index=False, float_format="%.6g")
    print(irfs.to_string())

    # Sensitivity: OIRFs of the FCVAR(p, r) profiled at the paper's (d, b) estimates.
    est_paper_db = fcvar_profile(x, config.EXP5_PAPER_D, config.EXP5_PAPER_B, config.EXP5_P, config.EXP5_RANK)
    est_paper_db.update(d=config.EXP5_PAPER_D, b=config.EXP5_PAPER_B)
    irfs_paper_db = irf_table(orthogonalized_irf(est_paper_db, config.EXP5_IRF_HORIZON))
    irfs_paper_db.insert(0, "d_b", "paper (d, b)")
    irfs.insert(0, "d_b", "ML estimate")
    pd.concat([irfs, irfs_paper_db]).to_csv(RESULTS / "exp5_oirf.csv", index=False, float_format="%.6g")
    print(irfs_paper_db.to_string())

    # Sensitivity: the same model fitted to X_t - mu with an estimated level parameter mu.
    est_mu = fcvar_estimate(x, config.EXP5_P, config.EXP5_RANK, grid_step=config.EXP5_DB_GRID_STEP,
                            level_param=True)

    summary = {
        "data": meta,
        "xcf_lag0": float(xcf[lags == 0][0]), "xcf_lag_minus80": float(xcf[0]), "xcf_lag_plus80": float(xcf[-1]),
        "xcf_max_lag": int(lags[np.argmax(xcf)]), "xcf_paper_lag0": config.EXP5_PAPER_XCF0,
        "lag_order_selected": selected, "lag_order_paper": config.EXP5_P_PAPER,
        "estimate_raw": {
            "d": est["d"], "se_d": est["se_d"], "b": est["b"], "se_b": est["se_b"],
            "alpha": est["alpha"].ravel().tolist(), "beta": est["beta"].ravel().tolist(),
            # beta re-expressed for standardized series, normalized to 1 on FCIX
            "beta_standardized": (est["beta"][:, 0] * x.std(axis=0) / (est["beta"][0, 0] * x.std(axis=0)[0])).tolist(),
            "rho": np.ravel(est["rho"]).tolist(), "zeta": np.ravel(est["zeta"]).tolist(),
            "Pi": est["Pi"].tolist(), "Sigma": est["Sigma"].tolist(), "cholesky_P": chol.tolist(),
            "loglik": est["loglik"], "converged": est["converged"],
        },
        "estimate_level_parameter": {
            "d": est_mu["d"], "b": est_mu["b"], "alpha": est_mu["alpha"].ravel().tolist(),
            "beta": est_mu["beta"].ravel().tolist(), "mu": est_mu["mu"].tolist(), "loglik": est_mu["loglik"],
        },
        "equilibrium_error": {"mean": float(eq.mean()), "std": float(eq.std()),
                              "share_outside_3sigma": float(np.mean(np.abs(eq - eq.mean()) > 3 * eq.std()))},
        "paper": {"d": config.EXP5_PAPER_D, "b": config.EXP5_PAPER_B, "beta": config.EXP5_PAPER_BETA,
                  "alpha": config.EXP5_PAPER_ALPHA, "rho": config.EXP5_PAPER_RHO,
                  "cholesky_P": config.EXP5_PAPER_CHOL, "apen_oirf": config.EXP5_PAPER_APEN_OIRF},
        "oirf": irfs.to_dict(orient="records"),
        "oirf_at_paper_d_b": {"loglik": est_paper_db["loglik"], "rows": irfs_paper_db.to_dict(orient="records")},
    }
    (RESULTS / "exp5_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    plot(x, pd.DatetimeIndex(frame.index), lags, xcf, eq, irf)
    print(json.dumps({k: v for k, v in summary.items() if k != "data"}, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
