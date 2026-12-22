"""Fractional differencing and univariate long-memory diagnostics (Section 3.1).

* Fractional difference operator Delta^d with truncation at the first
  observation (type-II fractional process), computed by FFT convolution.
* Extended local Whittle (ELW) estimator of Abadir, Distaso and Giraitis (2007),
  consistent for d in (-3/2, infinity), with bandwidth m = |T|^0.65 (Section 3.1).
* ADF / KPSS tests (statsmodels), sample ACF (statsmodels) and power spectral
  density (scipy.signal.periodogram).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import minimize_scalar
from scipy.signal import periodogram
from statsmodels.tsa.stattools import acf, adfuller, kpss


def frac_coefficients(d: float, n: int) -> np.ndarray:
    """Coefficients pi_k(d) of Delta^d = (1 - L)^d = sum_k pi_k(d) L^k, k = 0..n-1.

    Recursion pi_0 = 1, pi_k = pi_{k-1} (k - 1 - d) / k.
    """
    if n < 1:
        raise ValueError("n must be positive")
    k = np.arange(1, n, dtype=np.float64)
    coef = np.empty(n)
    coef[0] = 1.0
    coef[1:] = np.cumprod((k - 1.0 - d) / k)
    return coef


def frac_diff(x: np.ndarray, d: float) -> np.ndarray:
    """Truncated fractional difference Delta^d x_t = sum_{k=0}^{t-1} pi_k(d) x_{t-k}.

    Works column-wise on a (T,) or (T, p) array; FFT convolution (Jensen and
    Nielsen, 2014) gives O(T log T) cost.
    """
    values = np.asarray(x, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values[:, None]
    n = values.shape[0]
    if n == 0:
        raise ValueError("empty series")
    coef = frac_coefficients(d, n)
    size = next_fast_len(2 * n - 1, real=True)
    out = irfft(rfft(coef, size)[:, None] * rfft(values, size, axis=0), size, axis=0)[:n]
    return out[:, 0] if squeeze else out


# Custom implementation (Abadir, Distaso and Giraitis, 2007, Eqs. 2.2-2.6 and 3.1)
def _extended_dft(x: np.ndarray, m: int, n_corrections: int) -> tuple[np.ndarray, np.ndarray]:
    """Extended DFT w_X(lambda_j) = w(lambda_j) + k_n(lambda_j), j = 1..m.

    The first ``n_corrections`` observations are initial values: X_0 is
    x[n_corrections - 1], the DFT runs over X_1..X_n = x[n_corrections:], and
    Z_r = (Delta^{r-1} X)_n - (Delta^{r-1} X)_0, r = 1..p (ADG 2007, Eq. 2.4),
    enters k_n(lambda) = sum_r (1 - e^{i lambda})^{-r} e^{i lambda} Z_r / sqrt(2 pi n).
    """
    p = n_corrections
    observed = x[p:]
    n = observed.size
    lam = 2.0 * np.pi * np.arange(1, m + 1) / n
    phase = np.exp(1j * np.outer(lam, np.arange(1, n + 1)))
    w = phase @ observed / np.sqrt(2.0 * np.pi * n)
    e = np.exp(1j * lam)
    correction = np.zeros(m, dtype=np.complex128)
    for r in range(1, p + 1):
        diffs = np.diff(x, n=r - 1)  # diffs[k] = (Delta^{r-1} X) at position k + r - 1 of x
        z_r = diffs[-1] - diffs[p - 1 - (r - 1)]
        correction += e * z_r / (1.0 - e) ** r
    return lam, w + correction / np.sqrt(2.0 * np.pi * n)


def elw_objective(d: float, lam: np.ndarray, periodograms: dict[int, np.ndarray]) -> float:
    """Local Whittle objective R(d) = log(mean(lam^{2d} I_j)) - 2d mean(log lam) (ADG 2007, Eq. 3.1).

    I_j is the periodogram of the extended DFT with p(d) corrections, where p(d) is
    the integer with d in (p - 1/2, p + 1/2] (p = 0 for d <= 1/2: plain DFT).
    """
    p = max(0, int(np.ceil(d - 0.5)))
    periodogram_j = periodograms[p]
    return float(np.log(np.mean(lam ** (2.0 * d) * periodogram_j)) - 2.0 * d * np.mean(np.log(lam)))


def elw_estimate(
    series: np.ndarray, exponent: float = 0.65, bounds: tuple[float, float] = (-1.5, 2.5),
) -> dict[str, float]:
    """Extended local Whittle estimate of d with bandwidth m = floor(n^exponent).

    The first max-p observations are initial values of the extended DFT. The
    asymptotic standard error is 1 / (2 sqrt(m)) (ADG 2007, Theorem 3.2).
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or x.size < 20 or not np.all(np.isfinite(x)):
        raise ValueError("series must be a finite 1-D array with at least 20 observations")
    p_max = max(0, int(np.ceil(bounds[1] - 0.5)))
    n = x.size - p_max
    m = int(np.floor(n**exponent))
    periodograms = {}
    for p in range(p_max + 1):
        lam, w = _extended_dft(x[p_max - p:], m, p)  # the same n observations for every p
        periodograms[p] = np.abs(w) ** 2
    grid = np.linspace(bounds[0] + 1e-6, bounds[1] - 1e-6, 801)
    values = np.array([elw_objective(d, lam, periodograms) for d in grid])
    start = int(np.argmin(values))
    lo, hi = grid[max(start - 1, 0)], grid[min(start + 1, grid.size - 1)]
    result = minimize_scalar(elw_objective, bounds=(lo, hi), args=(lam, periodograms), method="bounded",
                             options={"xatol": 1e-8})
    return {"d": float(result.x), "se": 0.5 / np.sqrt(m), "m": float(m)}


def unit_root_tests(series: np.ndarray, adf_regression: str = "c", adf_autolag: str = "AIC",
                    kpss_regression: str = "c") -> dict[str, float]:
    """ADF (null: unit root) and KPSS (null: stationarity) tests, statsmodels implementations."""
    x = np.asarray(series, dtype=np.float64)
    adf_stat, adf_p, adf_lags, _, adf_crit, _ = adfuller(x, regression=adf_regression, autolag=adf_autolag)
    kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(x, regression=kpss_regression, nlags="auto")
    return {
        "adf_stat": float(adf_stat), "adf_pvalue": float(adf_p), "adf_lags": float(adf_lags),
        "adf_crit_5pct": float(adf_crit["5%"]),
        "kpss_stat": float(kpss_stat), "kpss_pvalue": float(kpss_p), "kpss_lags": float(kpss_lags),
        "kpss_crit_5pct": float(kpss_crit["5%"]),
    }


def sample_acf(series: np.ndarray, nlags: int) -> np.ndarray:
    """Sample autocorrelation function for lags 0..nlags (statsmodels ``acf``)."""
    return np.asarray(acf(np.asarray(series, dtype=np.float64), nlags=nlags, fft=True))


def power_spectral_density_db(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodogram PSD in dB/Hz over normalized frequency [0, 1] (1 = Nyquist).

    scipy.signal.periodogram with fs = 2 so that frequencies run from 0 to 1, the
    MATLAB ``periodogram`` convention of normalized frequency; no detrending, so
    the zero-frequency bin keeps the mass of the level.
    """
    freqs, pxx = periodogram(np.asarray(series, dtype=np.float64), fs=2.0, detrend=False)
    with np.errstate(divide="ignore"):
        return freqs, 10.0 * np.log10(pxx)


def cross_correlation(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample cross-correlation r_xy(k) = corr(x_{t+k}, y_t) for k = -max_lag..max_lag.

    Full-sample means and standard deviations with divisor n, the convention of the
    MATLAB ``crosscorr`` function (Box, Jenkins and Reinsel).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    n = x.size
    if not 0 <= max_lag < n:
        raise ValueError("max_lag must be in [0, n)")
    xc, yc = x - x.mean(), y - y.mean()
    denom = n * x.std() * y.std()
    lags = np.arange(-max_lag, max_lag + 1)
    values = np.array([
        np.dot(xc[k:], yc[: n - k]) if k >= 0 else np.dot(xc[: n + k], yc[-k:]) for k in lags
    ]) / denom
    return lags, values
