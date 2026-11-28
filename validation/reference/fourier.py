"""European Q prices from the closed-form transform (Lewis 2001).

With forward F = S exp((r - q) tau), x = log(F / K) and the martingale
characteristic function phi(u) = E^Q[exp(iu log(S_T / F))],

    C = exp(-r tau) [F - sqrt(F K)/pi * int_0^inf Re(exp(iux) phi(u - i/2)) / (u^2 + 1/4) du].

A single smooth integrand, so adaptive quadrature reaches about 1e-11
absolute. The self-tests check the formula against Black-Scholes.
"""

import itertools

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from .affine import closed_form_transform


def _lewis_call(phi, S, K, tau, r, q, epsabs):
    F = S * np.exp((r - q) * tau)
    x = np.log(F / K)

    def integrand(u):
        return (np.exp(1j * u * x) * phi(u - 0.5j)).real / (u * u + 0.25)

    total, pieces = 0.0, (0.0, 2.0, 10.0, 50.0, np.inf)
    for lo, hi in itertools.pairwise(pieces):
        total += quad(integrand, lo, hi, limit=500, epsabs=epsabs, epsrel=0)[0]
    return np.exp(-r * tau) * (F - np.sqrt(F * K) / np.pi * total)


def _finish(call, S, K, tau, r, q, kind):
    if kind == "call":
        return float(call)
    if kind == "put":
        return float(call - S * np.exp(-q * tau) + K * np.exp(-r * tau))
    raise ValueError("kind must be 'call' or 'put'")


def european(P, S, K, tau, v, kind="call", epsabs=1e-13):
    """Q price of a European option in the decoupled model."""
    drift = P.r - P.q

    def phi(u):
        z = 1j * u
        return closed_form_transform(P, z, tau, v, "Q") * np.exp(-z * drift * tau)

    call = _lewis_call(phi, S, K, tau, P.r, P.q, epsabs)
    return _finish(call, S, K, tau, P.r, P.q, kind)


def black_scholes(S, K, tau, sigma, r, q, kind="call"):
    """Closed-form Black-Scholes, plus Lewis on the lognormal CF for self-checks."""
    F = S * np.exp((r - q) * tau)
    s = sigma * np.sqrt(tau)
    d1 = np.log(F / K) / s + s / 2
    call = np.exp(-r * tau) * (F * ndtr(d1) - K * ndtr(d1 - s))
    return _finish(call, S, K, tau, r, q, kind)


def black_scholes_lewis(S, K, tau, sigma, r, q, kind="call"):
    def phi(u):
        return np.exp(-0.5 * sigma**2 * tau * (1j * u + u * u))

    call = _lewis_call(phi, S, K, tau, r, q, 1e-13)
    return _finish(call, S, K, tau, r, q, kind)
