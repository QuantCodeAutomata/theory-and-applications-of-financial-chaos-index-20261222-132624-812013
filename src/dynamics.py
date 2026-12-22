"""Coupled FCIX-VIX dynamical system of Section 3.3 (Eqs. 3.12-3.13).

    dF/dt = (gamma + theta) F^2 - alpha F,
    dV/dt = beta V^2 - delta V,

with alpha = T_{FCIX->VIX}, beta = T_{VIX->FCIX}, gamma = S_FCIX, delta = S_VIX and
theta = ApEn of the VIX -> FCIX orthogonalized impulse response.
"""

from __future__ import annotations

import numpy as np
import sympy as sp


# Custom implementation (paper Eq. 3.12), symbolic analysis with sympy
def system_equations() -> tuple[sp.Matrix, tuple[sp.Symbol, ...]]:
    """Right-hand side of Eq. (3.12) and its symbols (F, V, alpha, beta, gamma, delta, theta)."""
    f, v, a, b, g, d, th = sp.symbols("F V alpha beta gamma delta theta", real=True)
    rhs = sp.Matrix([(g + th) * f**2 - a * f, b * v**2 - d * v])
    return rhs, (f, v, a, b, g, d, th)


def critical_points(alpha: float, beta: float, gamma: float, delta: float, theta: float) -> list[tuple[float, float]]:
    """The four equilibria of Eq. (3.12): (F1, V1), (0, 0), (F1, 0), (0, V1)."""
    if gamma + theta == 0 or beta == 0:
        raise ValueError("gamma + theta and beta must be non-zero")
    f1, v1 = alpha / (gamma + theta), delta / beta
    return [(f1, v1), (0.0, 0.0), (f1, 0.0), (0.0, v1)]


def jacobian(alpha: float, beta: float, gamma: float, delta: float, theta: float,
             point: tuple[float, float]) -> np.ndarray:
    """Jacobian of Eq. (3.12) at ``point``, derived symbolically (sympy ``jacobian``)."""
    rhs, (f, v, a, b, g, d, th) = system_equations()
    jac = rhs.jacobian([f, v])
    subs = {f: point[0], v: point[1], a: alpha, b: beta, g: gamma, d: delta, th: theta}
    return np.array(jac.subs(subs).evalf(), dtype=np.float64)


def jacobian_as_printed(alpha: float, beta: float, gamma: float, delta: float, theta: float,
                        point: tuple[float, float]) -> np.ndarray:
    """Jacobian exactly as printed in Eq. (3.13), with theta in the off-diagonal entries.

    Eq. (3.12) is decoupled, so its derivative has zero off-diagonal entries; this
    variant is kept to report the consequence of the printed matrix.
    """
    f, v = point
    return np.array([[2.0 * (gamma + theta) * f - alpha, theta], [theta, 2.0 * beta * v - delta]])


def manifold_dimensions(jac: np.ndarray, tol: float = 1e-12) -> dict[str, object]:
    """Eigenvalues and dimensions of the stable, unstable and center subspaces.

    Dim(E^S), Dim(E^U), Dim(E^C) count eigenvalues with negative, positive and zero
    real part (center manifold theorem).
    """
    eig = np.linalg.eigvals(np.asarray(jac, dtype=np.float64))
    re = np.real(eig)
    dims = {"dim_stable": int(np.sum(re < -tol)), "dim_unstable": int(np.sum(re > tol)),
            "dim_center": int(np.sum(np.abs(re) <= tol))}
    assert sum(dims.values()) == eig.size
    if dims["dim_center"] > 0:
        kind = "non-hyperbolic"
    elif dims["dim_unstable"] == 0:
        kind = "stable node/focus (sink)"
    elif dims["dim_stable"] == 0:
        kind = "unstable node/focus (source)"
    else:
        kind = "saddle"
    return {"eigenvalues": eig, **dims, "type": kind}
