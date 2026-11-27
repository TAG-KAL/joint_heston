"""Finite spectral observation operators; research-only moment filter."""

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

from .model import Arguments


def observation_matrix(engine, r, tau, cutoff=120, nodes=64):
    if tau <= 0 or cutoff <= 0 or nodes < 1:
        raise ValueError("Invalid observation interval")
    if engine.n > 16:
        raise ValueError("Dense observation prototype limited to N<=16")
    x, w = roots_legendre(nodes)
    result = np.zeros((engine.n**2,) * 2, float)
    for u, a in zip((x + 1) * cutoff / 2, w * cutoff / 2):
        G = engine.operators(Arguments(z=1j * u))[1][0].dense()
        result += a * np.real(np.exp(-1j * u * r) * expm(tau * G)) / np.pi
    return result


def update(p, A):
    q = A.T @ np.asarray(p)
    Z = q[0]
    if not np.isfinite(Z) or Z <= 0:
        raise ValueError("Nonpositive predictive density; refine solver")
    return q / Z, float(np.log(Z))


def filter_returns(engine, returns, tau, p0, **kwargs):
    p = np.asarray(p0).reshape(-1, order="F")
    ll = 0.0
    for r in returns:
        p, logz = update(p, observation_matrix(engine, r, tau, **kwargs))
        ll += logz
    return p, ll
