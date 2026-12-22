"""Entropy measures: approximate entropy, transfer entropy and self-entropy.

* Approximate entropy (ApEn) of Eqs. (2.31)-(2.32), Pincus (1991).
* Shannon transfer entropy with quantile-based symbolic encoding as in the
  RTransferEntropy package (Behrendt et al., 2019) used in Section 3.3, Eq. (3.9).
* Self-entropy (information storage) of the ITS toolbox (Faes et al., 2015, 2017)
  under its linear Gaussian estimator, Section 3.3, Eq. (3.8).
"""

from __future__ import annotations

import numpy as np
from statsmodels.tsa.ar_model import AutoReg


# Custom implementation (paper Eqs. 2.31-2.32, Pincus 1991)
def approximate_entropy(
    series: np.ndarray, m: int = 2, r: float | None = None, r_factor: float = 0.2,
    chunk: int = 2048,
) -> float:
    """Approximate entropy ApEn(m, r) = Phi^m(r) - Phi^{m+1}(r) (Pincus, 1991).

    Phi^m(r) = (1/(n-m+1)) sum_i log C_i^m(r), with C_i^m(r) the fraction of
    length-m blocks within Chebyshev distance r of block i (self-matches counted).
    When ``r`` is None it is ``r_factor`` times the sample standard deviation.
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if not np.all(np.isfinite(x)):
        raise ValueError("series must be finite")
    if m < 1 or x.size < m + 2:
        raise ValueError("need m >= 1 and at least m + 2 observations")
    if r is None:
        r = r_factor * float(np.std(x))
    if r < 0:
        raise ValueError("r must be non-negative")

    def _phi(order: int) -> float:
        n_blocks = x.size - order + 1
        blocks = np.lib.stride_tricks.sliding_window_view(x, order)
        counts = np.empty(n_blocks)
        for start in range(0, n_blocks, chunk):
            part = blocks[start:start + chunk]
            dist = np.max(np.abs(part[:, None, :] - blocks[None, :, :]), axis=2)
            counts[start:start + chunk] = np.sum(dist <= r, axis=1)
        return float(np.mean(np.log(counts / n_blocks)))

    return _phi(m) - _phi(m + 1)


def quantile_symbols(series: np.ndarray, quantiles: tuple[float, ...] = (5.0, 95.0)) -> np.ndarray:
    """Symbolic encoding by empirical quantile cut points (RTransferEntropy ``quantiles``).

    Values at or below the first cut point get symbol 0, values above the last get
    len(quantiles); cut points follow numpy percentiles.
    """
    x = np.asarray(series, dtype=np.float64)
    cuts = np.percentile(x, quantiles)
    return np.searchsorted(cuts, x, side="left").astype(np.int64)


def _entropy_from_counts(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def _joint_entropy(*columns: np.ndarray) -> float:
    stacked = np.column_stack(columns)
    _, counts = np.unique(stacked, axis=0, return_counts=True)
    return _entropy_from_counts(counts.astype(np.float64))


def _embed(sym: np.ndarray, lag: int, n_out: int) -> list[np.ndarray]:
    """Columns sym_{t-1}, ..., sym_{t-lag} aligned to t = lag, ..., lag + n_out - 1."""
    return [sym[lag - k:lag - k + n_out] for k in range(1, lag + 1)]


# Custom implementation (paper Eq. 3.9; Shannon transfer entropy of Behrendt et al. 2019)
def shannon_transfer_entropy(
    source: np.ndarray, target: np.ndarray, lx: int = 1, ly: int = 1,
    quantiles: tuple[float, ...] = (5.0, 95.0),
) -> float:
    """Shannon transfer entropy T_{source -> target} in bits.

    T = H(I_t, I_{t-1..t-lx}) - H(I_{t-1..t-lx}) - H(I_t, I_{t-1..t-lx}, J_{t-1..t-ly})
        + H(I_{t-1..t-lx}, J_{t-1..t-ly}),
    with I the target and J the source after quantile encoding.
    """
    x = np.asarray(source, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("source and target must be 1-D arrays of equal length")
    lag = max(lx, ly)
    if x.size <= lag + 1:
        raise ValueError("series too short for the requested lags")
    sx, sy = quantile_symbols(x, quantiles), quantile_symbols(y, quantiles)
    n_out = sy.size - lag
    present = sy[lag:]
    past_y = _embed(sy, lag, n_out)[:ly]
    past_x = _embed(sx, lag, n_out)[:lx]
    te = (
        _joint_entropy(present, *past_y)
        - _joint_entropy(*past_y)
        - _joint_entropy(present, *past_y, *past_x)
        + _joint_entropy(*past_y, *past_x)
    )
    return float(te)


# Custom implementation (paper Eq. 3.8; linear Gaussian information storage of the ITS toolbox)
def linear_self_entropy(series: np.ndarray, p_max: int = 20, ic: str = "bic") -> dict[str, float]:
    """Self-entropy S_Y = I(Y_n; Y_n^-) = 0.5 * ln(var(Y) / var(e)) in nats.

    The past Y_n^- is represented by an AR(p) model fitted by OLS, with p chosen by
    ``ic`` up to ``p_max`` (the ITS toolbox selects the model order by BIC or AIC).
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or x.size <= 2 * p_max + 2:
        raise ValueError("series must be 1-D and longer than 2 * p_max + 2")
    x = x - x.mean()
    best_p, best_ic = 1, np.inf
    for p in range(1, p_max + 1):
        # Fit every order on the same sample (drop p_max initial values) so ICs compare.
        fit = AutoReg(x[p_max - p:], lags=p, trend="c").fit()
        value = fit.bic if ic == "bic" else fit.aic
        if value < best_ic:
            best_p, best_ic = p, value
    fit = AutoReg(x, lags=best_p, trend="c").fit()
    resid_var = float(np.var(fit.resid))
    total_var = float(np.var(x[best_p:]))
    assert resid_var <= total_var, "residual variance cannot exceed the series variance"
    return {"self_entropy": 0.5 * np.log(total_var / resid_var), "order": float(best_p)}
