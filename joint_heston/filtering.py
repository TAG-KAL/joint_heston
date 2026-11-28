"""Finite spectral observation operators; research-only moment filter."""

import weakref

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

from .model import Arguments

# Per-engine cache of the return-independent transition exponentials.
_KERNELS = weakref.WeakKeyDictionary()


def _observation_kernel(engine, tau, cutoff, nodes):
    """Frequencies u_k, weights a_k/pi and stacked expm(tau G(iu_k)); r-independent."""
    cache = _KERNELS.setdefault(engine, {})
    key = (float(tau), float(cutoff), int(nodes))
    if key not in cache:
        x, w = roots_legendre(nodes)
        us = (x + 1) * cutoff / 2
        exps = np.stack(
            [
                expm(tau * engine.operators(Arguments(z=1j * u))[1][0].dense())
                for u in us
            ]
        )
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))
        cache[key] = (us, w * cutoff / 2 / np.pi, exps.real.copy(), exps.imag.copy())
    return cache[key]


def observation_matrix(engine, r, tau, cutoff=120, nodes=64):
    if tau <= 0 or cutoff <= 0 or nodes < 1:
        raise ValueError("Invalid observation interval")
    if engine.n > 16:
        raise ValueError("Dense observation prototype limited to N<=16")
    us, weights, re, im = _observation_kernel(engine, tau, cutoff, nodes)
    # Re(e^{-iur} E) = cos(ur) Re E + sin(ur) Im E; only these weights depend on r.
    cos = weights * np.cos(us * r)
    sin = weights * np.sin(us * r)
    return np.tensordot(cos, re, 1) + np.tensordot(sin, im, 1)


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
