"""Exact Gaussian-square jump insertion for a linear-hat accumulator grid.
Unlike mark quadrature, integrates each hat over its true support, and can
be differentiated analytically in Gaussian mean/scale. Uniform grid only.
"""

import numpy as np
from scipy.special import ndtr

from ..differentiation.second_order import Jet, asjet


def _cdf(x):
    return x.fun(
        ndtr,
        lambda t: np.exp(-t * t / 2) / np.sqrt(2 * np.pi),
        lambda t: -t * np.exp(-t * t / 2) / np.sqrt(2 * np.pi),
    )


def _pdf(x):
    return (-0.5 * x * x).exp() / np.sqrt(2 * np.pi)


def _truncated(a, b, mu, sig):
    l = (a - mu) / sig
    h = (b - mu) / sig
    # survival representation for positive standardized lower endpoint.
    p1 = _cdf(h) - _cdf(l)
    p2 = _cdf(-l) - _cdf(-h)
    p = Jet.pack([np.where(l.v > 0, x, y) for x, y in zip(p2.a, p1.a)])
    pl, ph = _pdf(l), _pdf(h)
    m = (
        (mu * mu + sig * sig) * p
        + 2 * mu * sig * (pl - ph)
        + sig * sig * (l * pl - h * ph)
    )
    return p, m


def gaussian_square_jet(grid, mu, sigma):
    grid = np.asarray(grid, float)
    mu = asjet(mu)
    sig = asjet(sigma)
    if (
        grid.ndim != 1
        or len(grid) < 3
        or grid[0] != 0
        or not np.isfinite(grid).all()
        or grid[1] <= 0
        or not np.allclose(np.diff(grid), grid[1], rtol=1e-12, atol=1e-14)
        or sig.v <= 0
    ):
        raise ValueError(
            "Uniform nonnegative accumulator grid and positive Gaussian scale required"
        )
    n = len(grid)
    h = grid[1]
    r = np.sqrt(grid)
    p1, m1 = _truncated(r[:-1], r[1:], mu, sig)
    p2, m2 = _truncated(-r[1:], -r[:-1], mu, sig)
    p = p1 + p2
    m = m1 + m2
    left = (grid[1:] * p - m) / h
    right = (m - grid[:-1] * p) / h
    Q = np.zeros((4, n, n))
    for i in range(n):
        k = n - i - 1
        if k:
            Q[:, i, i : n - 1] += np.array(left.a)[:, :k]
            Q[:, i, i + 1 : n] += np.array(right.a)[:, :k]
        Q[0, i, -1] += 1.0
        Q[:, i, -1] -= np.array(p.a)[:, :k].sum(1)
    if (
        Q[0].min() < -1e-10
        or not np.isfinite(Q).all()
        or not np.allclose(Q[0].sum(1), 1.0, atol=1e-10)
    ):
        raise FloatingPointError("Gaussian-square insertion lost probability mass")
    return Jet.pack(Q)


def gaussian_square_matrix(grid, mu, sigma):
    return gaussian_square_jet(grid, mu, sigma).v
