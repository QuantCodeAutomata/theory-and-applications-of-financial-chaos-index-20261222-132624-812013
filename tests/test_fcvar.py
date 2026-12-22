"""FCVAR estimation and impulse responses on a simulated system with known parameters."""

from __future__ import annotations

import numpy as np
import pytest

from src.fcvar import (equilibrium_error, fcvar_estimate, lag_b, n_free_parameters,
                       orthogonalized_irf, rank_tests)
from src.fractional import frac_diff

D_TRUE, B_TRUE = 0.8, 0.6
ALPHA = np.array([[-0.3], [0.1]])
BETA = np.array([[1.0], [-1.0]])
GAMMA1 = np.array([[0.2, 0.0], [0.1, 0.1]])


@pytest.fixture(scope="module")
def simulated() -> np.ndarray:
    """FCVAR(1) of Eq. (3.3) with rank 1, simulated recursively (no deterministic terms)."""
    rng = np.random.default_rng(0)
    n_obs = 1500
    x = np.zeros((n_obs, 2))
    eps = rng.normal(size=(n_obs, 2)) * [1.0, 2.0]
    pi = ALPHA @ BETA.T
    for t in range(n_obs):
        hist = x[: t + 1].copy()
        hist[t] = 0.0
        x[t] = (-frac_diff(hist, D_TRUE)[t] + pi @ frac_diff(lag_b(hist, B_TRUE), D_TRUE - B_TRUE)[t]
                + GAMMA1 @ frac_diff(lag_b(hist, B_TRUE), D_TRUE)[t] + eps[t])
    return x


def test_lag_b_has_no_contemporaneous_term() -> None:
    x = np.zeros(10)
    x[-1] = 1.0
    assert lag_b(x, 0.4)[-1] == pytest.approx(0.0)


def test_fcvar_recovers_parameters(simulated: np.ndarray) -> None:
    est = fcvar_estimate(simulated, k=1, r=1)
    assert est["d"] == pytest.approx(D_TRUE, abs=0.1)
    assert est["beta"][1, 0] == pytest.approx(-1.0, abs=0.15)
    assert est["alpha"][0, 0] < 0
    assert np.allclose(est["Pi"], est["alpha"] @ est["beta"].T)
    ec = equilibrium_error(simulated, est["beta"], est["rho"])
    assert ec.shape == (simulated.shape[0], 1)


def test_rank_tests_loglik_monotone_in_rank(simulated: np.ndarray) -> None:
    table = rank_tests(simulated, k=1)
    assert list(table["rank"]) == [0, 1, 2]
    assert table["loglik"].is_monotonic_increasing
    assert n_free_parameters(2, 1, 1, level_param=True) == 2 + 2 + 1 + 4 + 1 + 2 + 2
    assert n_free_parameters(2, 1, 1, level_param=False) == 2 + 2 + 1 + 4 + 1 + 2


def test_oirf_impact_equals_cholesky_factor(simulated: np.ndarray) -> None:
    est = fcvar_estimate(simulated, k=1, r=1)
    irf = orthogonalized_irf(est, horizon=10)
    chol = np.linalg.cholesky(est["Sigma"])
    assert np.allclose(irf[0], chol)
    assert irf[0, 0, 1] == 0.0  # recursive ordering: variable 1 does not react on impact to shock 2
    assert irf.shape == (11, 2, 2)


def test_level_parameter_makes_d_b_invariant_to_affine_rescaling(simulated: np.ndarray) -> None:
    """With the level parameter mu the profile likelihood of (d, b) is invariant to X -> c X + m."""
    sub = simulated[:600]
    est = fcvar_estimate(sub, k=0, r=1, grid_step=0.2, level_param=True)
    shifted = sub * np.array([1e-3, 20.0]) + np.array([5e-4, 19.0])
    est_s = fcvar_estimate(shifted, k=0, r=1, grid_step=0.2, level_param=True)
    assert abs(est["d"] - est_s["d"]) < 2e-3
    assert abs(est["b"] - est_s["b"]) < 2e-3
    assert np.allclose(est_s["mu"], est["mu"] * np.array([1e-3, 20.0]) + np.array([5e-4, 19.0]), atol=0.05 * 20)
