"""Analytic derivatives of Gaussian quadrature via symmetric Jacobi matrices.
The eigenvector derivative fixes the weight derivative; no parameter differencing.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import digamma, gammaln

from .structural import basis_value_direction


def rule(diag, off, dd, do, mass, dmass):
    x, U = eigh_tridiagonal(diag, off)
    dJ = np.diag(dd) + np.diag(do, 1) + np.diag(do, -1)
    A = U.T @ dJ @ U
    gap = x[None, :] - x[:, None]
    K = np.divide(A, gap, out=np.zeros_like(A), where=~np.eye(len(x), dtype=bool))
    dU = U @ K
    return x, mass * U[0] ** 2, np.diag(A), dmass * U[0] ** 2 + 2 * mass * U[0] * dU[0]


def laguerre_rule(n, k, dk):
    j = np.arange(n)
    i = j[1:]
    off = np.sqrt(i * (i + k - 1))
    return rule(2 * j + k, off, np.full(n, dk), dk * i / (2 * off), 1.0, 0.0)


def jacobi_rule(n, k, dk):
    # compactified [0,1] measure (1-x)^(k-2) dx
    a = k - 2
    j = np.arange(n, dtype=float)
    t = 2 * j[1:] + a
    diag = np.empty(n)
    dd = np.empty(n)
    diag[0] = -a / (a + 2)
    dd[0] = -2 / (a + 2) ** 2
    diag[1:] = -a * a / (t * (t + 2))
    dd[1:] = -2 * a / (t * (t + 2)) + a * a * (2 * t + 2) / (t * t * (t + 2) ** 2)
    i = j[1:]
    off = 2 * i * (i + a) / (t * np.sqrt(t * t - 1))
    do = off * (1 / (i + a) - 1 / t - t / (t * t - 1))
    x, w, dx, dw = rule(diag, off, dk * dd, dk * do, 1 / (k - 1), -dk / (k - 1) ** 2)
    return (x + 1) / 2, w, dx / 2, dw


def multiply_direction(b, delta, t, dk, ds, dt=0.0):
    x, w, dx, dw = laguerre_rule(b.n, b.k + delta, dk)
    scale = 1 + b.s * t
    dscale = ds * t + b.s * dt
    v = b.s * x / scale
    dv = ds * x / scale + b.s * dx / scale - v * dscale / scale
    L = b.values(v)
    dL = basis_value_direction(b, v, dk, ds) + (b.D.T @ L) * dv
    pref = np.exp(
        delta * np.log(b.s)
        + gammaln(b.k + delta)
        - gammaln(b.k)
        - (b.k + delta) * np.log(scale)
    )
    dp = pref * (
        delta * ds / b.s
        + dk * (digamma(b.k + delta) - digamma(b.k) - np.log(scale))
        - (b.k + delta) * dscale / scale
    )
    B = (L * w) @ L.T
    dB = (dL * w) @ L.T + (L * dw) @ L.T + (L * w) @ dL.T
    return pref * B, dp * B + pref * dB
