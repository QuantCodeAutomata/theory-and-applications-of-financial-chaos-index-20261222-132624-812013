"""Experiment 6: information dynamics of FCIX_t and VIX_t and the coupled system of Section 3.3.

Shannon transfer entropy (Eq. 3.9/3.11) in both directions, self-entropy (Eq. 3.8/3.10)
of each series, theta = ApEn of the VIX -> FCIX OIRF of the FCVAR of Section 3.2, the
critical points of the dynamical system Eq. (3.12) and their stability via the
Jacobian (Eq. 3.13) and the center manifold theorem.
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
from src.dynamics import critical_points, jacobian, jacobian_as_printed, manifold_dimensions
from src.entropy import approximate_entropy, linear_self_entropy, shannon_transfer_entropy
from src.fcvar import fcvar_estimate, orthogonalized_irf
from src.pipeline import study_fcix_vix

RESULTS = Path(__file__).resolve().parents[1] / "results"


def information_flows(fcix: np.ndarray, vix: np.ndarray) -> dict[str, float]:
    """alpha = T_{FCIX->VIX}, beta = T_{VIX->FCIX} (bits), gamma = S_FCIX, delta = S_VIX (nats)."""
    te = dict(lx=config.EXP6_TE_LAG, ly=config.EXP6_TE_LAG, quantiles=config.EXP6_TE_QUANTILES)
    s_f = linear_self_entropy(fcix, p_max=config.EXP6_SE_P_MAX)
    s_v = linear_self_entropy(vix, p_max=config.EXP6_SE_P_MAX)
    return {
        "alpha": shannon_transfer_entropy(fcix, vix, **te),
        "beta": shannon_transfer_entropy(vix, fcix, **te),
        "gamma": s_f["self_entropy"], "delta": s_v["self_entropy"],
        "ar_order_fcix": s_f["order"], "ar_order_vix": s_v["order"],
    }


def theta_from_fcvar(x: np.ndarray) -> float:
    """ApEn of the 80-day OIRF labelled VIX -> FCIX (iVrF) in Section 3.2 (Figure 15).

    The path the paper labels VIX -> FCIX has a non-zero contemporaneous value in VIX
    units (about 0.135 at t_0), i.e. irf[:, VIX, FCIX]: the response of the second
    Cholesky variable to the first orthogonalized shock.
    """
    est = fcvar_estimate(x, config.EXP5_P, config.EXP5_RANK, grid_step=config.EXP5_DB_GRID_STEP)
    irf = orthogonalized_irf(est, config.EXP5_IRF_HORIZON)
    return approximate_entropy(irf[:, 1, 0], m=config.APEN_M, r_factor=config.APEN_R_FACTOR)


def stability_table(p: dict[str, float]) -> pd.DataFrame:
    """Critical points of Eq. (3.12) with eigenvalues and manifold dimensions of both Jacobians."""
    args = (p["alpha"], p["beta"], p["gamma"], p["delta"], p["theta"])
    names = ("(F1,V1)", "(0,0)", "(F1,0)", "(0,V1)")
    rows = []
    for name, point in zip(names, critical_points(*args)):
        for variant, jac_fn in (("derived", jacobian), ("as_printed_eq_3_13", jacobian_as_printed)):
            info = manifold_dimensions(jac_fn(*args, point))
            eig = np.sort_complex(info["eigenvalues"])
            rows.append({
                "point": name, "F": point[0], "V": point[1], "jacobian": variant,
                "eig_1": float(np.real(eig[0])), "eig_2": float(np.real(eig[1])),
                "dim_stable": info["dim_stable"], "dim_unstable": info["dim_unstable"],
                "dim_center": info["dim_center"], "type": info["type"],
            })
    return pd.DataFrame(rows)


def plot_phase(p: dict[str, float], f_max: float, v_max: float) -> None:
    """Phase portrait of Eq. (3.12) with its critical points."""
    f1, v1 = critical_points(p["alpha"], p["beta"], p["gamma"], p["delta"], p["theta"])[0]
    fg, vg = np.meshgrid(np.linspace(0, 1.5 * max(f1, f_max), 25), np.linspace(0, 1.5 * max(v1, v_max), 25))
    df = (p["gamma"] + p["theta"]) * fg**2 - p["alpha"] * fg
    dv = p["beta"] * vg**2 - p["delta"] * vg
    fig, ax = plt.subplots(figsize=(7, 5))
    norm = np.hypot(df / fg.max(), dv / vg.max()) + 1e-300
    ax.quiver(fg, vg, df / fg.max() / norm, dv / vg.max() / norm, angles="xy", color="0.5")
    ax.plot([f1, 0, f1, 0], [v1, 0, 0, v1], "ro", label="critical points of Eq. (3.12)")
    ax.plot([f_max], [v_max], "b^", label="sample maximum (FCIX, VIX)")
    ax.set(xlabel="FCIX", ylabel="VIX", title="Phase portrait of the FCIX-VIX system, Eq. (3.12)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp6_phase_portrait.png", dpi=130)
    plt.close(fig)


def run() -> dict:
    """Run Section 3.3 and save the tables, the summary and the figure."""
    frame, meta = study_fcix_vix()
    fcix, vix = frame["FCIX"].to_numpy(), frame["VIX"].to_numpy()
    RESULTS.mkdir(exist_ok=True)
    flows = information_flows(fcix, vix)
    flows["theta"] = theta_from_fcvar(frame[["FCIX", "VIX"]].to_numpy())
    # Sensitivity: transfer entropy of the first differences (the paper does not state the input transform).
    te = dict(lx=config.EXP6_TE_LAG, ly=config.EXP6_TE_LAG, quantiles=config.EXP6_TE_QUANTILES)
    flows_diff = {
        "alpha": shannon_transfer_entropy(np.diff(fcix), np.diff(vix), **te),
        "beta": shannon_transfer_entropy(np.diff(vix), np.diff(fcix), **te),
    }
    print(flows, flows_diff)

    table = pd.DataFrame([
        {"quantity": k, "value": flows[k], "paper": config.EXP6_PAPER[k]}
        for k in ("alpha", "beta", "gamma", "delta", "theta")
    ])
    table["value_first_differences"] = [flows_diff.get(k, np.nan) for k in table["quantity"]]
    table.to_csv(RESULTS / "exp6_information_flows.csv", index=False, float_format="%.6f")

    stab = stability_table(flows)
    stab_paper = stability_table({**config.EXP6_PAPER})
    stab["inputs"], stab_paper["inputs"] = "estimated", "paper_values"
    stab_all = pd.concat([stab, stab_paper], ignore_index=True)
    stab_all.to_csv(RESULTS / "exp6_stability.csv", index=False, float_format="%.6g")
    print(stab_all.to_string())

    f1, v1 = critical_points(**{k: flows[k] for k in ("alpha", "beta", "gamma", "delta", "theta")})[0]
    plot_phase(flows, float(fcix.max()), float(vix.max()))
    summary = {
        "sample": {k: meta[k] for k in ("n_assets", "n_aligned", "aligned_first", "aligned_last")},
        "settings": {"te_lag": config.EXP6_TE_LAG, "te_quantiles": list(config.EXP6_TE_QUANTILES),
                     "se_p_max": config.EXP6_SE_P_MAX, "apen_m": config.APEN_M,
                     "apen_r_factor": config.APEN_R_FACTOR},
        "flows": flows, "flows_first_differences": flows_diff,
        "critical_point": {"F1": f1, "V1": v1, "paper": list(config.EXP6_PAPER_CRITICAL_POINT)},
        "sample_stats": {"fcix_max": float(fcix.max()), "fcix_mean": float(fcix.mean()),
                         "vix_max": float(vix.max()), "vix_mean": float(vix.mean())},
        "te_ratio_vix_to_fcix_over_fcix_to_vix": flows["beta"] / flows["alpha"],
    }
    (RESULTS / "exp6_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    run()
