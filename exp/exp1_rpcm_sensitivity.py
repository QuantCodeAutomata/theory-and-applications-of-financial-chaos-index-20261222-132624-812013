"""Experiment 1: sensitivity of the Perron-Frobenius eigenvalue of 3x3 RPCMs (Example 1, Section 2.1).

Run: python -m exp.exp1_rpcm_sensitivity
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.pcm import condition_numbers

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run() -> pd.DataFrame:
    """Condition numbers for the baseline and the four perturbed triplets."""
    triplets = (config.EXP1_BASELINE,) + tuple(config.EXP1_PERTURBED)
    labels = ["baseline"] + [f"perturbed_{i}" for i in range(1, len(config.EXP1_PERTURBED) + 1)]
    rows = []
    for label, (a, b, g), paper in zip(labels, triplets, config.EXP1_PAPER_COND):
        row = {"matrix": label, **condition_numbers(a, b, g, n=config.EXP1_N), "paper_cond": paper}
        row["rel_diff_vs_paper"] = row["cond_spectral"] / paper - 1.0
        rows.append(row)
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp1_condition_numbers.csv", index=False, float_format="%.6f")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(table))
    ax.semilogy(x, table["cond_spectral"], "o-", label="cond(λ=3; A), spectral norm")
    ax.semilogy(x, table["bound_frobenius"], "s--", label="Frobenius-norm bound")
    ax.semilogy(x, table["paper_cond"], "x", markersize=10, label="paper (Example 1)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(table["matrix"], rotation=20)
    ax.set_ylabel("condition number (log scale)")
    ax.set_title("Eigenvalue condition number of perturbed 3x3 RPCMs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_condition_numbers.png", dpi=120)
    plt.close(fig)
    return table


if __name__ == "__main__":
    print(run().to_string(index=False))
