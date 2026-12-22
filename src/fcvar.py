"""Fractionally cointegrated VAR (FCVAR) of Johansen and Nielsen (2012), Section 3.2.

Model (paper Eq. 3.3), with L_b = 1 - Delta^b:

    Delta^d X_t = alpha Delta^{d-b} L_b (beta' X_t + rho') + sum_{i=1}^k Gamma_i Delta^d L_b^i X_t
                  + zeta + eps_t,

estimated by maximum likelihood as in the FCVAR program of Nielsen and Popiel (2016):
for fixed (d, b) the unrestricted constant zeta and the Gamma_i are concentrated out
by OLS, alpha, beta and rho follow from reduced-rank regression (Johansen, 1995),
and the profile likelihood is maximized numerically over (d, b).
Fractional differences are truncated at the first observation (type-II processes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import minimize
from scipy.stats import chi2

from src.fractional import frac_diff


# Custom implementation (Johansen and Nielsen, 2012; Nielsen and Popiel, 2016)
def lag_b(x: np.ndarray, b: float) -> np.ndarray:
    """Fractional lag operator L_b x = (1 - Delta^b) x; it only involves past values."""
    return x - frac_diff(x, b)


def fcvar_regressors(
    x: np.ndarray, d: float, b: float, k: int, r_constant: bool = True, unr_constant: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Regressand Z0 = Delta^d X, error-correction regressors Z1 and short-run regressors Z2.

    Z1 = Delta^{d-b} L_b [X, 1] (the column of ones carries the restricted constant rho),
    Z2 = [Delta^d L_b X, ..., Delta^d L_b^k X, 1] (the ones carry zeta).
    """
    x = np.asarray(x, dtype=np.float64)
    n_obs = x.shape[0]
    z0 = frac_diff(x, d)
    level = np.column_stack([x, np.ones(n_obs)]) if r_constant else x
    z1 = frac_diff(lag_b(level, b), d - b)
    blocks = []
    lagged = x
    for _ in range(k):
        lagged = lag_b(lagged, b)
        blocks.append(frac_diff(lagged, d))
    if unr_constant:
        blocks.append(np.ones((n_obs, 1)))
    z2 = np.column_stack(blocks) if blocks else None
    return z0, z1, z2


def _residualize(y: np.ndarray, z2: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """OLS residuals of y on z2 and the coefficient matrix (rows: regressors)."""
    if z2 is None:
        return y, None
    coef, *_ = np.linalg.lstsq(z2, y, rcond=None)
    return y - z2 @ coef, coef


def fcvar_profile(
    x: np.ndarray, d: float, b: float, k: int, r: int, r_constant: bool = True, unr_constant: bool = True,
) -> dict:
    """Concentrated ML estimates for fixed (d, b) and cointegration rank r.

    Returns loglik, alpha (p x r), beta (p x r, first r rows normalized to I_r), rho (r,),
    Pi = alpha beta', Gamma (list of p x p), zeta (p,), Sigma (p x p), residuals (T x p).
    """
    x = np.asarray(x, dtype=np.float64)
    n_obs, p = x.shape
    if not 0 <= r <= p:
        raise ValueError("rank must be between 0 and the dimension")
    z0, z1, z2 = fcvar_regressors(x, d, b, k, r_constant, unr_constant)
    r0, _ = _residualize(z0, z2)
    r1, _ = _residualize(z1, z2)
    s00 = r0.T @ r0 / n_obs
    s01 = r0.T @ r1 / n_obs
    s11 = r1.T @ r1 / n_obs
    if r > 0:
        # Johansen reduced-rank regression: S10 S00^{-1} S01 v = lambda S11 v
        eigvals, eigvecs = linalg.eigh(s01.T @ np.linalg.solve(s00, s01), s11)
        order = np.argsort(eigvals)[::-1]
        v = eigvecs[:, order[:r]]
        beta_star = v @ np.linalg.inv(v[:r, :r])
        alpha = s01 @ beta_star @ np.linalg.inv(beta_star.T @ s11 @ beta_star)
        ec = z1 @ beta_star
    else:
        beta_star = np.zeros((z1.shape[1], 0))
        alpha = np.zeros((p, 0))
        ec = np.zeros((n_obs, 0))
    # Short-run coefficients given alpha, beta*: OLS of Z0 - alpha beta*' Z1 on Z2
    target = z0 - ec @ alpha.T
    resid, coef = _residualize(target, z2)
    sigma = resid.T @ resid / n_obs
    sign, logdet = np.linalg.slogdet(sigma)
    if sign <= 0:
        raise np.linalg.LinAlgError("residual covariance is not positive definite")
    loglik = -0.5 * n_obs * (p * np.log(2.0 * np.pi) + p + logdet)
    gammas, zeta = [], np.zeros(p)
    if coef is not None:
        gammas = [coef[i * p:(i + 1) * p].T for i in range(k)]
        if unr_constant:
            zeta = coef[k * p]
    beta = beta_star[:p]
    rho = beta_star[p] if r_constant and r > 0 else np.zeros(r)
    return {
        "loglik": float(loglik), "alpha": alpha, "beta": beta, "rho": rho, "Pi": alpha @ beta.T,
        "Gamma": gammas, "zeta": zeta, "Sigma": sigma, "residuals": resid, "n_obs": n_obs,
    }


def _numerical_hessian(func, point: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function."""
    dim = point.size
    hess = np.empty((dim, dim))
    for i in range(dim):
        for j in range(dim):
            ei, ej = np.eye(dim)[i] * step, np.eye(dim)[j] * step
            hess[i, j] = (func(point + ei + ej) - func(point + ei - ej)
                          - func(point - ei + ej) + func(point - ei - ej)) / (4 * step**2)
    return hess


def fcvar_estimate(
    x: np.ndarray, k: int, r: int, db_bounds: tuple[float, float] = (0.01, 2.0),
    grid_step: float = 0.1, r_constant: bool = True, unr_constant: bool = True,
    level_param: bool = False, start: np.ndarray | None = None,
) -> dict:
    """Maximum likelihood FCVAR(k) with rank r: profile likelihood maximized over (d, b[, mu]).

    With ``level_param`` the model is fitted to X_t - mu, with the level mu estimated
    jointly with (d, b) (Johansen and Nielsen, 2016, "The role of initial values in
    conditional sum-of-squares estimation of nonstationary fractional time series
    models"; level parameter of the Nielsen and Popiel, 2016, FCVAR program); mu
    starts at X_1. A coarse grid over (d, b) with b <= d (0 < b <= d, Johansen and
    Nielsen, 2012) supplies the start for L-BFGS-B unless ``start`` (a previous
    ``theta``) is given; standard errors of (d, b) come
    from the numerical Hessian of the profile log-likelihood.
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = db_bounds
    p = x.shape[1]
    mu0 = x[0].copy()
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    n_mu = p if level_param else 0

    def unpack(theta: np.ndarray) -> tuple[float, float, np.ndarray]:
        mu = mu0 + scale * theta[2:] if level_param else np.zeros(p)
        return float(theta[0]), float(theta[1]), mu

    def negll(theta: np.ndarray) -> float:
        d, b, mu = unpack(theta)
        return -fcvar_profile(x - mu, d, b, k, r, r_constant, unr_constant)["loglik"]

    if start is None:
        grid = np.arange(lo + grid_step / 2, hi, grid_step)
        candidates = [(d, b) for d in grid for b in grid if b <= d + 1e-12]
        values = [negll(np.r_[c, np.zeros(n_mu)]) for c in candidates]
        start = np.r_[candidates[int(np.argmin(values))], np.zeros(n_mu)]
    bounds = [(lo, hi), (lo, hi)] + [(None, None)] * n_mu
    result = minimize(negll, start, method="L-BFGS-B", bounds=bounds,
                      options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 1000})
    d_hat, b_hat, mu_hat = unpack(result.x)
    est = fcvar_profile(x - mu_hat, d_hat, b_hat, k, r, r_constant, unr_constant)
    try:
        cov = np.linalg.inv(_numerical_hessian(negll, result.x))
        se = np.sqrt(np.clip(np.diag(cov)[:2], 0.0, None))
    except np.linalg.LinAlgError:
        se = np.array([np.nan, np.nan])
    est.update({"d": d_hat, "b": b_hat, "mu": mu_hat, "se_d": float(se[0]), "se_b": float(se[1]),
                "k": k, "r": r, "converged": bool(result.success),
                "theta": np.asarray(result.x)})
    return est


def n_free_parameters(p: int, k: int, r: int, r_constant: bool = True, unr_constant: bool = True,
                      level_param: bool = False) -> int:
    """Free parameters: (d, b), alpha and beta up to normalization, rho, Gamma_i, zeta, mu."""
    count = 2 + p * r + (p - r) * r + k * p * p
    if level_param:
        count += p
    if r_constant:
        count += r
    if unr_constant:
        count += p
    return count


def lag_selection(x: np.ndarray, k_max: int, **kwargs) -> pd.DataFrame:
    """AIC, BIC and HQC for k = 0..k_max in the unrestricted (full rank) model."""
    x = np.asarray(x, dtype=np.float64)
    n_obs, p = x.shape
    rows = []
    for k in range(k_max + 1):
        est = fcvar_estimate(x, k, p, **kwargs)
        n_par = n_free_parameters(p, k, p, **{key: kwargs[key] for key in
                                              ("r_constant", "unr_constant", "level_param") if key in kwargs})
        ll = est["loglik"]
        rows.append({"k": k, "d": est["d"], "b": est["b"], "loglik": ll,
                     "AIC": -2 * ll + 2 * n_par, "BIC": -2 * ll + np.log(n_obs) * n_par,
                     "HQC": -2 * ll + 2 * np.log(np.log(n_obs)) * n_par})
    return pd.DataFrame(rows)


# Custom implementation (Johansen and Nielsen, 2012, Theorem 10; MacKinnon and Nielsen, 2014)
def simulate_trace_pvalue(lr: float, q: int, d: float, b: float, n_obs: int, n_sim: int = 2000,
                          seed: int = 0, r_constant: bool = True, unr_constant: bool = True) -> float:
    """Monte Carlo p-value of the LR trace statistic for p - r = ``q`` for b >= 1/2.

    Under the null the q common trends satisfy Delta^d X_t = eps_t; the statistic of
    rank 0 against rank q is simulated in that q-dimensional system with the same
    regressors as the estimated model (Z1 = Delta^{d-b} L_b [X, 1], unrestricted
    constant concentrated out), d and b fixed at their estimates and Gaussian eps.
    """
    if q < 1 or n_sim < 1 or n_obs < 10:
        raise ValueError("q, n_sim must be >= 1 and n_obs >= 10")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_sim)
    for i in range(n_sim):
        x = frac_diff(rng.standard_normal((n_obs, q)), -d)
        z0, z1, z2 = fcvar_regressors(x, d, b, 0, r_constant, unr_constant)
        r0, _ = _residualize(z0, z2)
        r1, _ = _residualize(z1, z2)
        s00, s01, s11 = r0.T @ r0 / n_obs, r0.T @ r1 / n_obs, r1.T @ r1 / n_obs
        eig = np.sort(np.real(linalg.eigvals(np.linalg.solve(s11, s01.T @ np.linalg.solve(s00, s01)))))[::-1]
        stats[i] = -n_obs * np.sum(np.log(1.0 - np.clip(eig[:q], 0.0, 1.0 - 1e-15)))
    return float(np.mean(stats >= lr))


def rank_tests(x: np.ndarray, k: int, n_sim: int = 2000, seed: int = 0, **kwargs) -> pd.DataFrame:
    """Likelihood-ratio trace tests of rank r against rank p (Johansen and Nielsen, 2012).

    For b < 1/2 the LR statistic is asymptotically chi-square with (p - r)^2 degrees
    of freedom (Johansen and Nielsen, 2012, Theorem 11); for b >= 1/2 the limit is a
    fractional Dickey-Fuller distribution whose p-value is simulated with ``n_sim``
    draws (``simulate_trace_pvalue``). The (d, b) of the model under the null is used.
    """
    x = np.asarray(x, dtype=np.float64)
    p = x.shape[1]
    fits = [fcvar_estimate(x, k, r, **kwargs) for r in range(p + 1)]
    # Rank r is nested in rank r + 1 at equal (d, b, mu): restart a fit from the
    # optimum of the neighbouring rank when that gives a higher likelihood.
    for r in list(range(1, p + 1)) + list(range(p - 1, -1, -1)):
        neighbour = fits[r - 1] if r > 0 and fits[r - 1]["loglik"] > fits[r]["loglik"] else None
        if r < p and neighbour is None:
            neighbour = fits[r + 1]
        if neighbour is not None:
            refit = fcvar_estimate(x, k, r, start=neighbour["theta"], **kwargs)
            if refit["loglik"] > fits[r]["loglik"]:
                fits[r] = refit
    ll_full = fits[p]["loglik"]
    rows = []
    for r, fit in enumerate(fits):
        lr = 2.0 * (ll_full - fit["loglik"])
        dof = (p - r) ** 2
        if r == p:
            pval = np.nan
        elif fit["b"] < 0.5:
            pval = float(chi2.sf(lr, dof))
        else:
            pval = simulate_trace_pvalue(
                lr, p - r, fit["d"], fit["b"], x.shape[0], n_sim, seed,
                kwargs.get("r_constant", True), kwargs.get("unr_constant", True))
        rows.append({"rank": r, "d": fit["d"], "b": fit["b"], "loglik": fit["loglik"],
                     "LR": lr if r < p else np.nan, "pvalue": pval if r < p else np.nan})
    return pd.DataFrame(rows)


def equilibrium_error(x: np.ndarray, beta: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Long-run equilibrium series beta' X_t + rho' (T x r)."""
    return np.asarray(x, dtype=np.float64) @ beta + rho


def orthogonalized_irf(est: dict, horizon: int) -> np.ndarray:
    """Cholesky-orthogonalized impulse responses of the FCVAR (paper Eqs. 3.4-3.5).

    The deterministic terms drop out; the system is iterated from zero history with
    eps_0 = P e_j and eps_t = 0 afterwards, where P P' = Sigma (lower triangular).
    X_t = -sum_{s>=1} pi_s(d) X_{t-s} + alpha beta' (Delta^{d-b} L_b X)_t
          + sum_i Gamma_i (Delta^d L_b^i X)_t + eps_t
    has a right-hand side that depends only on the past, because Delta^d - 1 and L_b
    have no contemporaneous term. Returns irf[h, i, j]: response of variable i at
    horizon h to a one-standard-deviation orthogonal shock in variable j.
    """
    d, b = est["d"], est["b"]
    pi_mat, gammas = est["Pi"], est["Gamma"]
    p = pi_mat.shape[0]
    chol = np.linalg.cholesky(est["Sigma"])
    irf = np.zeros((horizon + 1, p, p))
    for j in range(p):
        path = np.zeros((horizon + 1, p))
        for t in range(horizon + 1):
            path[t] = 0.0
            hist = path[: t + 1]
            value = -frac_diff(hist, d)[t]  # -(Delta^d - 1) X_t with X_t = 0 placeholder
            value = value + pi_mat @ frac_diff(lag_b(hist, b), d - b)[t]
            lagged = hist
            for gamma in gammas:
                lagged = lag_b(lagged, b)
                value = value + gamma @ frac_diff(lagged, d)[t]
            if t == 0:
                value = value + chol[:, j]
            path[t] = value
        irf[:, :, j] = path
    return irf
