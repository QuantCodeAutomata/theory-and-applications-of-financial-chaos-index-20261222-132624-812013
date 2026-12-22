"""Retrospective kernel change-point detection of Section 2.4 (Eqs. 2.47-2.51).

The segment cost is the Gaussian-kernel cost of Eq. (2.49),
    cost(y_{a+1..b}) = (b - a) - (1 / (b - a)) * sum_{s,t} exp(-gamma ||y_s - y_t||^2),
and the optimal segmentation with K* change points is found by dynamic
programming (Eqs. 2.50-2.51) with ``ruptures.Dynp``.
"""

from __future__ import annotations

import numpy as np
import ruptures as rpt
from ruptures.base import BaseCost
from ruptures.exceptions import NotEnoughPoints
from scipy.spatial.distance import pdist, squareform


def median_heuristic_gamma(signal: np.ndarray) -> float:
    """gamma = 1 / median of the pairwise squared distances (the median heuristic)."""
    values = np.asarray(signal, dtype=np.float64).reshape(len(signal), -1)
    distances = pdist(values, metric="sqeuclidean")
    median = float(np.median(distances))
    if median <= 0:
        raise ValueError("median pairwise distance is zero; gamma is undefined")
    return 1.0 / median


class ExactGaussianKernelCost(BaseCost):
    """Gaussian-kernel segment cost of Eq. (2.49) with O(1) evaluation by 2-D prefix sums.

    Unlike ``ruptures.costs.CostRbf`` the scaled squared distances are not clipped,
    so the cost is exactly Eq. (2.49).
    """

    model = "exact_rbf"

    def __init__(self, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.gamma = float(gamma)
        self.min_size = 1
        self._prefix: np.ndarray | None = None
        self.signal: np.ndarray | None = None

    def fit(self, signal: np.ndarray) -> "ExactGaussianKernelCost":
        values = np.asarray(signal, dtype=np.float64)
        self.signal = values.reshape(len(values), -1)
        gram = np.exp(-self.gamma * squareform(pdist(self.signal, metric="sqeuclidean")))
        prefix = np.zeros((gram.shape[0] + 1, gram.shape[1] + 1))
        prefix[1:, 1:] = gram.cumsum(axis=0).cumsum(axis=1)
        self._prefix = prefix
        return self

    def error(self, start: int, end: int) -> float:
        if end - start < self.min_size:
            raise NotEnoughPoints
        p = self._prefix
        block = p[end, end] - p[start, end] - p[end, start] + p[start, start]
        # Diagonal entries of the Gram matrix are exp(0) = 1, so their sum is (end - start).
        return float((end - start) - block / (end - start))


def kernel_segmentation(
    signal: np.ndarray, n_bkps: int, gamma: float | None = None, min_size: int = 2
) -> dict[str, object]:
    """Optimal segmentation with ``n_bkps`` change points (Eqs. 2.50-2.51).

    Returns the breakpoints (end indices of each segment, last one = len(signal)),
    the gamma used and the total cost.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < (n_bkps + 1) * min_size:
        raise ValueError("signal too short for the requested number of segments")
    if gamma is None:
        gamma = median_heuristic_gamma(values)
    cost = ExactGaussianKernelCost(gamma)
    # ruptures Dynp: exact dynamic programming over all admissible change points (jump=1).
    algo = rpt.Dynp(custom_cost=cost, min_size=min_size, jump=1).fit(values)
    bkps = algo.predict(n_bkps=n_bkps)
    total = sum(cost.error(a, b) for a, b in zip([0] + bkps[:-1], bkps))
    return {"breakpoints": [int(b) for b in bkps], "gamma": float(gamma), "cost": float(total)}
