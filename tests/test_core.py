"""Unit tests of the src/ components on synthetic inputs with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.changepoint import kernel_segmentation, median_heuristic_gamma
from src.dynamics import critical_points, jacobian, jacobian_as_printed, manifold_dimensions
from src.entropy import approximate_entropy, linear_self_entropy, shannon_transfer_entropy
from src.fractional import elw_estimate, frac_diff, power_spectral_density_db, sample_acf
from src.pcm import adjugate, condition_numbers, perron_eigenvalue, rpcm_3x3
from src.rpct import (consensus_lambda_max, fcix_from_returns, gross_returns, inconsistency,
                      monthly_mean, rank1_cpd, rpcm_slice)


# ---------------------------------------------------------------- Example 1 (PCMs)
def test_rpcm_is_reciprocal_with_unit_diagonal() -> None:
    a = rpcm_3x3(1.875, 0.205, 0.580)
    assert np.allclose(np.diag(a), 1.0)
    assert np.allclose(a * a.T, 1.0)


def test_consistent_rpcm_has_perron_root_n_and_unit_condition() -> None:
    alpha, gamma = 2.0, 3.0
    res = condition_numbers(alpha, alpha * gamma, gamma)
    assert res["lambda_max"] == pytest.approx(3.0, abs=1e-10)
    assert res["cond_spectral"] >= 1.0 - 1e-12  # cond >= 1 at a simple eigenvalue
    assert res["cond_spectral"] <= res["bound_frobenius"] + 1e-12  # ||.||_2 <= ||.||_F


@pytest.mark.parametrize("triplet,expected", list(zip((config.EXP1_BASELINE,) + config.EXP1_PERTURBED,
                                                  config.EXP1_PAPER_COND)))
def test_example1_condition_numbers_match_paper(triplet: tuple, expected: float) -> None:
    assert condition_numbers(*triplet)["cond_spectral"] == pytest.approx(expected, abs=1.5e-3)


def test_adjugate_matches_inverse_times_determinant() -> None:
    m = np.array([[2.0, 1.0, 0.5], [0.3, 4.0, 1.0], [1.0, 0.2, 3.0]])
    assert np.allclose(adjugate(m), np.linalg.det(m) * np.linalg.inv(m))


def test_perron_eigenvalue_exceeds_n_for_inconsistent_matrix() -> None:
    assert perron_eigenvalue(rpcm_3x3(1.875, 0.205, 0.580)) > 3.0


# ---------------------------------------------------------------- RPCT and FCIX
def _returns(n_t: int = 60, n: int = 8, scale: float = 0.02, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(0.0, scale, size=(n_t, n)))


def test_gross_returns_lag_uses_past_prices_only() -> None:
    idx = pd.bdate_range("2000-01-03", periods=6)
    closes = pd.DataFrame({"A": [1, 2, 4, 8, 16, 32], "B": [1.0] * 6}, index=idx, dtype=float)
    r = gross_returns(closes, lag=2)
    assert len(r) == 4 and r.index[0] == idx[2]
    assert np.allclose(r["A"], 4.0) and np.allclose(r["B"], 1.0)


def test_rank1_cpd_matches_dense_tensor_error() -> None:
    r = _returns()
    out = rank1_cpd(r)
    dense = np.stack([rpcm_slice(row) for row in r])
    approx = out["z"][:, None, None] * np.outer(out["x"], out["y"])[None]
    rel = np.linalg.norm(dense - approx) / np.linalg.norm(dense)
    assert out["rel_error"] == pytest.approx(rel, rel=1e-8)
    assert np.all(out["x"] > 0) and np.all(out["y"] > 0) and np.all(out["z"] >= 0)


def test_rank1_cpd_is_stationary_point_of_dense_problem() -> None:
    """The best rank-1 fit of the dense tensor: no single-block update lowers the error."""
    r = _returns(seed=3)
    out = rank1_cpd(r)
    dense = np.stack([rpcm_slice(row) for row in r])
    x, y, z = out["x"], out["y"], out["z"]
    z_star = np.einsum("tij,i,j->t", dense, x, y) / ((x @ x) * (y @ y))
    assert np.allclose(z, z_star, rtol=1e-6)


def test_fcix_is_zero_when_all_returns_equal() -> None:
    """Identical gross returns across assets give consistent slices of all ones: psi = 0."""
    idx = pd.bdate_range("2001-01-01", periods=30)
    common = np.exp(np.random.default_rng(1).normal(0, 0.01, 30))
    returns = pd.DataFrame(np.repeat(common[:, None], 5, axis=1), index=idx)
    fcix, _ = fcix_from_returns(returns)
    assert np.allclose(fcix.to_numpy(), 0.0, atol=1e-10)


def test_fcix_increases_with_cross_sectional_dispersion() -> None:
    idx = pd.bdate_range("2001-01-01", periods=200)
    low, _ = fcix_from_returns(pd.DataFrame(_returns(200, 20, 0.01, 5), index=idx))
    high, _ = fcix_from_returns(pd.DataFrame(_returns(200, 20, 0.04, 5), index=idx))
    assert high.mean() > low.mean() > 0


def test_inconsistency_and_lambda_formulae() -> None:
    x, y = np.array([1.0, 2.0]), np.array([1.0, 0.5])
    assert np.allclose(consensus_lambda_max(x, y, np.array([1.0])), [2.0])
    assert inconsistency(np.array([3.0]), 3)[0] == 0.0
    with pytest.raises(ValueError):
        rank1_cpd(np.array([[1.0, -1.0]]))


def test_monthly_mean_groups_calendar_months() -> None:
    idx = pd.to_datetime(["2000-01-03", "2000-01-31", "2000-02-01"])
    out = monthly_mean(pd.Series([1.0, 3.0, 5.0], index=idx))
    assert list(out.to_numpy()) == [2.0, 5.0]


# ---------------------------------------------------------------- change points
def test_kernel_segmentation_recovers_mean_shifts() -> None:
    rng = np.random.default_rng(0)
    signal = np.concatenate([rng.normal(0, 0.1, 40), rng.normal(3, 0.1, 30), rng.normal(0, 0.1, 50)])
    out = kernel_segmentation(signal, n_bkps=2)
    assert out["breakpoints"] == [40, 70, 120]
    assert median_heuristic_gamma(signal) > 0


# ---------------------------------------------------------------- entropy
def test_apen_regular_series_lower_than_random() -> None:
    rng = np.random.default_rng(0)
    assert approximate_entropy(np.sin(np.arange(300) / 3.0)) < approximate_entropy(rng.normal(size=300))
    assert approximate_entropy(np.ones(50)) == pytest.approx(0.0, abs=1e-12)


def test_transfer_entropy_detects_direction() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    y = np.empty_like(x)
    y[0] = 0.0
    y[1:] = 0.9 * x[:-1] + 0.3 * rng.normal(size=4999)
    assert shannon_transfer_entropy(x, y) > 5 * shannon_transfer_entropy(y, x)


def test_linear_self_entropy_of_ar1_matches_closed_form() -> None:
    rng = np.random.default_rng(2)
    phi = 0.9
    e = rng.normal(size=20000)
    x = np.zeros_like(e)
    for t in range(1, e.size):
        x[t] = phi * x[t - 1] + e[t]
    out = linear_self_entropy(x, p_max=5)
    assert out["self_entropy"] == pytest.approx(-0.5 * np.log(1 - phi**2), rel=0.03)


# ---------------------------------------------------------------- fractional integration
def test_frac_diff_inverts_cumsum() -> None:
    x = np.random.default_rng(0).normal(size=50)
    assert np.allclose(frac_diff(np.cumsum(x), 1.0), x)
    assert np.allclose(frac_diff(frac_diff(x, 0.4), -0.4), x)


@pytest.mark.parametrize("d_true", [0.3, 0.8, 1.2])
def test_elw_recovers_d_of_fractional_noise(d_true: float) -> None:
    e = np.random.default_rng(4).normal(size=4000)
    x = frac_diff(e, -d_true)
    assert elw_estimate(x, exponent=0.65)["d"] == pytest.approx(d_true, abs=0.1)


def test_acf_and_psd_shapes_and_ranges() -> None:
    x = np.random.default_rng(0).normal(size=500)
    acf_vals = sample_acf(x, 80)
    assert acf_vals.shape == (81,) and acf_vals[0] == pytest.approx(1.0)
    freqs, psd = power_spectral_density_db(x + 5.0)
    assert freqs[0] == 0.0 and freqs[-1] == pytest.approx(1.0)
    assert psd[0] == np.max(psd)  # a non-zero mean concentrates power at frequency zero


# ---------------------------------------------------------------- dynamical system
def test_critical_point_and_manifolds_from_paper_parameters() -> None:
    p = config.EXP6_PAPER
    pts = critical_points(p["alpha"], p["beta"], p["gamma"], p["delta"], p["theta"])
    f1, v1 = pts[0]
    assert f1 == pytest.approx(0.006, abs=5e-4) and v1 == pytest.approx(75.954, abs=1e-3)
    jac = jacobian(p["alpha"], p["beta"], p["gamma"], p["delta"], p["theta"], (f1, v1))
    assert np.allclose(jac, np.diag([p["alpha"], p["delta"]]))
    dims = manifold_dimensions(jac)
    assert (dims["dim_stable"], dims["dim_unstable"], dims["dim_center"]) == (0, 2, 0)
    printed = manifold_dimensions(jacobian_as_printed(p["alpha"], p["beta"], p["gamma"], p["delta"],
                                                      p["theta"], (f1, v1)))
    assert printed["type"] == "saddle"
    origin = manifold_dimensions(jacobian(p["alpha"], p["beta"], p["gamma"], p["delta"], p["theta"], (0, 0)))
    assert origin["dim_stable"] == 2
