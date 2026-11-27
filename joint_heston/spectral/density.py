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


def density_terms(P, bases, nodes=48):
    """Laplace projection (C.9.6), Jacobi-weighted compactification of [0,infinity)."""
    b1, b2 = bases
    out = []
    for t, A in density_quadrature(P, bases, nodes):
        B1 = [b1.multiply(d, t) for d in (0, 0.5, 1)]
        B2 = [b2.multiply(d, t) for d in (0, 0.5, 1)]
        out.extend(
            [
                (A[0, 0], B1[2], B2[0]),
                (A[1, 1], B1[0], B2[2]),
                (2 * A[0, 1], B1[1], B2[1]),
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
