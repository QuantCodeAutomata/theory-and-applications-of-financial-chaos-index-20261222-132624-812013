"""Reciprocal pairwise comparison matrices (RPCMs) and eigenvalue sensitivity.

Implements Section 2.1 of the paper: construction of a 3x3 RPCM from a triplet
(alpha, beta, gamma), the adjugate of 3*I - A, the eigenvalue condition number
cond(lambda = 3; A) = ||adj(3I - A)||_2 / p'_A(3) and its Frobenius-norm and
max-element upper bounds (Example 1).
"""

from __future__ import annotations

import numpy as np


def _check_triplet(alpha: float, beta: float, gamma: float) -> None:
    """Raise ValueError unless all three entries are strictly positive and finite."""
    for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be strictly positive and finite, got {value}")


def rpcm_3x3(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """3x3 RPCM A = [[1, a, b], [1/a, 1, g], [1/b, 1/g, 1]] (Example 1)."""
    _check_triplet(alpha, beta, gamma)
    a, b, g = float(alpha), float(beta), float(gamma)
    matrix = np.array(
        [[1.0, a, b], [1.0 / a, 1.0, g], [1.0 / b, 1.0 / g, 1.0]], dtype=np.float64
    )
    assert np.allclose(matrix * matrix.T, 1.0), "reciprocity a_ij * a_ji = 1 violated"
    return matrix


def rpcm_from_vector(weights: np.ndarray) -> np.ndarray:
    """Consistent RPCM a_ij = w_i / w_j built from a positive vector (Definition 3)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or np.any(w <= 0):
        raise ValueError("weights must be a non-empty 1-D positive vector")
    return np.outer(w, 1.0 / w)


def adjugate(matrix: np.ndarray) -> np.ndarray:
    """Adjugate (transpose of the cofactor matrix) of a square matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    n = m.shape[0]
    if m.ndim != 2 or m.shape[1] != n:
        raise ValueError("matrix must be square")
    cofactors = np.empty_like(m)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(m, i, axis=0), j, axis=1)
            cofactors[i, j] = (-1) ** (i + j) * (np.linalg.det(minor) if n > 1 else 1.0)
    return cofactors.T


def adjugate_3i_minus_a(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Closed-form adj(3*I_3 - A) of Example 1."""
    _check_triplet(alpha, beta, gamma)
    a, b, g = float(alpha), float(beta), float(gamma)
    return np.array(
        [
            [3.0, 2 * a + b / g, 2 * b + a * g],
            [2 / a + g / b, 3.0, b / a + 2 * g],
            [2 / b + 1 / (a * g), a / b + 2 / g, 3.0],
        ],
        dtype=np.float64,
    )


def decomposition_bound(alpha: float, beta: float, gamma: float) -> float:
    """Sum of Frobenius norms of the matrices in adj(3I - A) = 2A + B (Section 2.1).

    B = [[1, b/g, a g], [g/b, 1, b/a], [1/(a g), a/b, 1]]. Section 2.1 prints an extra
    identity term, I + 2A + B, whose diagonal (4) does not match adj(3I - A) (diagonal 3);
    the identity is therefore omitted. The triangle inequality makes
    2||A||_F + ||B||_F an upper bound on ||adj(3I - A)||_2.
    """
    a, b, g = float(alpha), float(beta), float(gamma)
    b_mat = np.array([[1.0, b / g, a * g], [g / b, 1.0, b / a], [1 / (a * g), a / b, 1.0]])
    assert np.allclose(2 * rpcm_3x3(a, b, g) + b_mat, adjugate_3i_minus_a(a, b, g))
    return float(
        2 * np.linalg.norm(rpcm_3x3(a, b, g), "fro")
        + np.linalg.norm(b_mat, "fro")
    )


def perron_eigenvalue(matrix: np.ndarray) -> float:
    """Largest real part among the eigenvalues (Perron-Frobenius root of a positive matrix)."""
    return float(np.max(np.real(np.linalg.eigvals(np.asarray(matrix, dtype=np.float64)))))


def condition_numbers(alpha: float, beta: float, gamma: float, n: int = 3) -> dict[str, float]:
    """Eigenvalue condition number at lambda = N and its two upper bounds (Example 1).

    cond(lambda=N; A) = ||adj(N I - A)||_2 / p'_A(N), with p'_A(N) = N^(N-1) for a
    consistent RPCM. The Frobenius bound uses ||.||_F and the max-element bound
    (1/9) max(max(3, a, b, g, a g, b/g), 1/min(a, b, g, a g, b/g)).
    """
    if n != 3:
        raise ValueError("the closed form of Example 1 is for N = 3")
    adj = adjugate_3i_minus_a(alpha, beta, gamma)
    a_mat = rpcm_3x3(alpha, beta, gamma)
    # The closed form must coincide with the cofactor definition of the adjugate.
    assert np.allclose(adj, adjugate(n * np.eye(n) - a_mat), rtol=1e-9, atol=1e-9)
    derivative = float(n ** (n - 1))  # p'_A(3) = 3^(3-1) = 9
    a, b, g = alpha, beta, gamma
    entries = (a, b, g, a * g, b / g)
    max_element = max(max((3.0,) + entries), 1.0 / min(entries))
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "cond_spectral": float(np.linalg.norm(adj, ord=2) / derivative),
        "bound_frobenius": float(np.linalg.norm(adj, ord="fro") / derivative),
        "bound_max_element": float(max_element / derivative),
        "bound_decomposition": float(decomposition_bound(alpha, beta, gamma) / derivative),
        "lambda_max": perron_eigenvalue(a_mat),
        "consistency_gap": float(a * g - b),
    }
