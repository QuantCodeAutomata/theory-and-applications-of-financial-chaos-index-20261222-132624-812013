"""Reciprocal pairwise comparison tensors (RPCTs) and their rank-1 consensus.

Section 2.2 of the paper: the frontal slice of the RPCT at time t is the RPCM
A^(t) = r^(t) o (1 / r^(t))^T built from the lag-l gross returns
r^(t) = C^(t) / C^(t-l) (Eq. 2.40). The consensus tensor is the rank-1 polyadic
approximation A_tilde = z o (x o y^T) of Eq. (2.36) with x, y > 0 and z >= 0.

Every slice is itself rank one, so all quantities needed by the alternating
least-squares solver (inner products with A, ||A||_F) are evaluated from the
N x |T| return matrix without materialising the N x N x |T| tensor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def gross_returns(closes: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Lag-l gross rates of return r^(t) = C^(t) / C^(t-l) (Eq. 2.40).

    ``closes`` is a date x asset panel of strictly positive prices without gaps.
    The first ``lag`` rows, which have no C^(t-l), are dropped.
    """
    if lag < 1:
        raise ValueError("lag must be a positive integer")
    if closes.isna().any().any() or (closes <= 0).any().any():
        raise ValueError("closes must be strictly positive with no missing values")
    if len(closes) <= lag:
        raise ValueError("need more than `lag` observations")
    returns = closes / closes.shift(lag)
    return returns.iloc[lag:]


def rpcm_slice(r: np.ndarray) -> np.ndarray:
    """Frontal slice A^(t) with a_ij = r_i / r_j (Figure 1); for tests and small N only."""
    r = np.asarray(r, dtype=np.float64)
    return np.outer(r, 1.0 / r)


def rank1_cpd(
    returns: np.ndarray, max_iter: int = 500, tol: float = 1e-12
) -> dict[str, np.ndarray | float | int]:
    """Constrained rank-1 polyadic decomposition of the RPCT (Eq. 2.36).

    Minimises sum_t ||r_t s_t^T - z_t x y^T||_F^2 with s_t = 1 / r_t by alternating
    least squares; each block update is the exact minimiser given the other two
    blocks. Starting from positive x, y the updates are positive combinations of
    positive vectors, so x, y > 0 and z >= 0 hold at every sweep (the constraints
    of Eq. 2.36 are never active).

    Parameters
    ----------
    returns : array (|T|, N) of gross returns r^(t) > 0.
    max_iter : maximum number of ALS sweeps.
    tol : stop when the relative decrease of the squared residual is below tol.

    Returns
    -------
    dict with x (N,), y (N,), z (|T|,), rel_error = ||A - A_tilde||_F / ||A||_F,
    n_iter, converged.
    """
    r_mat = np.asarray(returns, dtype=np.float64)
    if r_mat.ndim != 2 or r_mat.size == 0:
        raise ValueError("returns must be a non-empty 2-D array (|T|, N)")
    if not np.all(np.isfinite(r_mat)) or np.any(r_mat <= 0):
        raise ValueError("returns must be finite and strictly positive")
    s_mat = 1.0 / r_mat
    # ||A||_F^2 = sum_t ||r_t||^2 ||s_t||^2 for rank-one slices.
    norm_a_sq = float(np.sum(np.sum(r_mat**2, axis=1) * np.sum(s_mat**2, axis=1)))
    # Initialise with the cross-sectional means, a positive starting point.
    x = r_mat.mean(axis=0)
    y = s_mat.mean(axis=0)
    z = np.ones(r_mat.shape[0])
    previous = np.inf
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        rx, sy = r_mat @ x, s_mat @ y  # <r_t, x>, <s_t, y>
        z = rx * sy / (x @ x * (y @ y))
        sy = s_mat @ y
        x = r_mat.T @ (z * sy) / ((y @ y) * (z @ z))
        rx = r_mat @ x
        y = s_mat.T @ (z * rx) / ((x @ x) * (z @ z))
        sy = s_mat @ y
        inner = float(np.sum(z * rx * sy))  # <A, A_tilde>
        norm_t_sq = float((z @ z) * (x @ x) * (y @ y))  # ||A_tilde||_F^2
        resid_sq = max(norm_a_sq - 2.0 * inner + norm_t_sq, 0.0)
        if np.isfinite(previous) and previous - resid_sq <= tol * max(previous, 1e-300):
            converged = True
            break
        previous = resid_sq
    # Balance the scale: ||x|| = ||y||, all magnitude in z (A_tilde is unchanged).
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    z = z * nx * ny
    x, y = x / nx, y / ny
    assert np.all(x > 0) and np.all(y > 0) and np.all(z >= 0), "Eq. (2.36) constraints violated"
    return {
        "x": x,
        "y": y,
        "z": z,
        "rel_error": float(np.sqrt(resid_sq / norm_a_sq)),
        "n_iter": n_iter,
        "converged": converged,
    }


def consensus_lambda_max(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Largest eigenvalue of each consensus slice z_t x y^T, equal to z_t <y, x>.

    A rank-one matrix u v^T has the single non-zero eigenvalue v^T u.
    """
    return np.asarray(z, dtype=np.float64) * float(np.dot(y, x))


def inconsistency(lambda_max: np.ndarray, n: int) -> np.ndarray:
    """Inconsistency psi(t) = (lambda_max^(t) - N) / (N - 1) (Eq. 2.30 / Eq. 2.43)."""
    if n < 2:
        raise ValueError("N must be at least 2")
    return (np.asarray(lambda_max, dtype=np.float64) - n) / (n - 1)


def fcix_from_returns(
    returns: pd.DataFrame, max_iter: int = 500, tol: float = 1e-12
) -> tuple[pd.Series, dict]:
    """Daily FCIX_t = psi(t) of the rank-1 consensus of the RPCT built from ``returns``.

    Returns the series indexed like ``returns`` and the decomposition output.
    """
    decomposition = rank1_cpd(returns.to_numpy(), max_iter=max_iter, tol=tol)
    lam = consensus_lambda_max(decomposition["x"], decomposition["y"], decomposition["z"])
    psi = inconsistency(lam, returns.shape[1])
    return pd.Series(psi, index=returns.index, name="FCIX"), decomposition


def monthly_mean(series: pd.Series) -> pd.Series:
    """Average of the daily values within each calendar month (Section 2.3)."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")
    return series.groupby(series.index.to_period("M")).mean()
