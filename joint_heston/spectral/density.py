"""Rational pricing-density potential projection."""

import numpy as np
from scipy.special import roots_jacobi


def density_quadrature(P, bases, nodes=48):
    """Return (Laplace node, weighted numerator matrix) pairs."""
    if P.premium == 0:
        return []
    b1, b2 = bases
    ks = b1.k + b2.k
    if ks <= 1:
        raise ValueError("Unregularized density Galerkin entries require k1+k2>1")
    y, w = roots_jacobi(nodes, ks - 2, 0)
    x = (y + 1) / 2
    w = w / 2 ** (ks - 1)
    scale = 1 / np.sqrt(b1.s * b2.s)
    _, _, _, M, H = P.density_matrices
    out = []
    for xx, ww in zip(x, w):
        t = scale * xx / (1 - xx)
        weight = ww * scale / (1 - xx) ** ks
        out.append((t, weight * (2 * P.premium * M + P.premium**2 * t * H)))
    return out


def density_batches(nodes, bases, fields=1):
    """Outer node blocks that bound temporary connection-factor storage."""
    width = max(1, (2**19) // (fields * max(b.n for b in bases) ** 2))
    for start in range(0, nodes, width):
        yield slice(start, min(nodes, start + width))


def density_terms(P, bases, nodes=48):
    """Laplace projection (C.9.6), Jacobi-weighted compactification of [0,infinity)."""
    b1, b2 = bases
    out = []
    grid = density_quadrature(P, bases, nodes)
    # Limit temporary factor arrays to batches when requesting many nodes.
    for block in density_batches(len(grid), bases):
        ts, weights = zip(*grid[block])
        ts = np.array(ts)
        left = [jet.value for jet in b1.multiplication_family((0, 0.5, 1), ts)]
        right = [jet.value for jet in b2.multiplication_family((0, 0.5, 1), ts)]
        for i, A in enumerate(weights):
            out.extend(
                [
                    (A[0, 0], left[2][i], right[0][i]),
                    (A[1, 1], left[0][i], right[2][i]),
                    (2 * A[0, 1], left[1][i], right[1][i]),
                ]
            )
    return out


def density_source(P, bases, D, nodes=48):
    """Projected rational residual times exp(D.V); scalar normalization excluded."""
    a, b = bases
    out = np.zeros((a.n, b.n), complex)
    for t, A in density_quadrature(P, bases, nodes):
        x = [a.project(D[0] - t, d) for d in (0, 0.5, 1)]
        y = [b.project(D[1] - t, d) for d in (0, 0.5, 1)]
        out += (
            A[0, 0] * np.outer(x[2], y[0])
            + A[1, 1] * np.outer(x[0], y[2])
            + 2 * A[0, 1] * np.outer(x[1], y[1])
        )
    return out
