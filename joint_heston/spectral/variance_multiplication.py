"""Finite gamma–Laguerre multiplication factors and their shape derivatives (C.13)."""

from functools import lru_cache

import numpy as np
from scipy.special import digamma, gammaln, polygamma

from . import recurrences
from .variance_connection import connection_factor


def _log_q(k, n):
    # q[j+1]/q[j] = sqrt((j+1)/(j+k)). Taking the first step separately
    # also works for shapes small enough that k-1 rounds to -1.
    steps = np.empty(n)
    steps[0] = 0.0
    if n > 1:
        steps[1] = -0.5 * np.log(k)
        steps[2:] = -0.5 * np.log1p((k - 1) / np.arange(2, n))
    return np.cumsum(steps)


def _shape_sequences(k, n, order):
    if not order:
        return ()
    i = np.arange(1, n) - 1 + k
    # Backward summation adds positive terms in the trigamma recurrence.
    psi = np.full(n, digamma(k + (n - 1)))
    psi[:-1] -= np.cumsum(1 / i[::-1])[::-1]
    if order == 1:
        return (psi,)
    tri = np.full(n, polygamma(1, k + (n - 1)))
    tri[:-1] += np.cumsum(1 / i[::-1] ** 2)[::-1]
    return psi, tri


def _binomial(delta, n):
    values = np.ones(n)
    values[1:] = np.cumprod((delta - np.arange(n - 1)) / np.arange(1, n))
    return values


def _factor_data(n, k, delta, u, order):
    """Lower connection factor and its first/second k derivatives at unit scale."""
    u = np.asarray(u)
    if (
        not np.isfinite([k, delta]).all()
        or not np.isfinite(u).all()
        or k <= 0
        or k + delta <= 0
        or np.any(u.real <= -1)
        or u.ndim > 1
    ):
        raise ValueError("Multiplication projection not integrable")
    if u.ndim or u != 0:
        factors = connection_factor(n, k, 1.0, delta, u, order)
        return [factors[i] for i in (0, 1, 3)[: order + 1]]
    shape = k + delta
    log_q = _log_q(k, n)
    log_q_target = _log_q(shape, n)
    gamma_ratio = gammaln(shape) - gammaln(k)
    seq = _shape_sequences(k, n, order)
    shifted_seq = _shape_sequences(shape, n, order)
    factors = [np.zeros((n, n)) for _ in range(order + 1)]
    log_scale = gamma_ratio / 2 - log_q_target
    rows, cols = np.tril_indices(n)
    binomial = _binomial(delta, n)[rows - cols]
    active = binomial != 0
    rows, cols, binomial = rows[active], cols[active], binomial[active]
    value = np.sign(binomial) * np.exp(
        log_q[rows] + log_scale[cols] + np.log(abs(binomial))
    )
    factors[0][rows, cols] = value
    if order:
        d = 0.5 * (shifted_seq[0][cols] - seq[0][rows])
        factors[1][rows, cols] = d * value
    if order == 2:
        e = 0.5 * (shifted_seq[1][cols] - seq[1][rows])
        factors[2][rows, cols] = (e + d * d) * value
    return factors


def _gram(n, k, delta, u, order):
    L, *shape_derivatives = _factor_data(n, k, delta, u, order)
    Lt = L.swapaxes(-2, -1)
    values = [L @ Lt]
    if order:
        Lk = shape_derivatives[0]
        one_side = Lk @ Lt
        values.append(one_side + one_side.swapaxes(-2, -1))
    if order == 2:
        one_side = shape_derivatives[1] @ Lt
        values.append(
            one_side + one_side.swapaxes(-2, -1) + 2 * (Lk @ Lk.swapaxes(-2, -1))
        )
    if any(not np.isfinite(v).all() for v in values):
        raise ArithmeticError("Variance multiplication exceeds finite arithmetic range")
    return tuple(values)


@lru_cache(maxsize=16)
def _square_root_partials(n, k, order):
    values = _gram(n, k, 0.5, 0.0, order)
    for value in values:
        value.setflags(write=False)
    return values


def unit_gram(n, k, delta, u, order=0):
    """Shape partials through order 0, 1 or 2 at s=1 and dimensionless tilt u."""
    if n < 1 or order not in (0, 1, 2):
        raise ValueError("Expected positive cutoff and derivative order 0, 1 or 2")
    if delta == 0.5 and np.ndim(u) == 0 and u == 0 and n <= 128:
        return _square_root_partials(n, k, order)
    return _gram(n, k, delta, u, order)


def variance_derivative(x, k, s, transpose=False):
    """Apply ordinary variance differentiation along axis zero."""
    x = np.asarray(x)
    n = len(x)
    ratio = recurrences.adjacent_ratios(k, n - 1)
    y = np.zeros_like(x, dtype=np.result_type(x, float))
    if transpose:
        for j in range(n - 1):
            y[j + 1] = ratio[j] * (x[j] / s - y[j])
    else:
        for j in reversed(range(n - 1)):
            y[j] = ratio[j] * (x[j + 1] / s - y[j + 1])
    return y


def sqrt_factor_action(x, k, s, transpose=False):
    """Apply the triangular C.13.4 factor using only its scaled Toeplitz diagonals."""
    x = np.asarray(x)
    n = len(x)
    q, qt = _log_q(k, n), _log_q(k + 0.5, n)
    binomial = _binomial(0.5, n)
    pref = 0.25 * np.log(s) + 0.5 * (gammaln(k + 0.5) - gammaln(k))
    y = np.zeros_like(x, dtype=np.result_type(x, float)).reshape(n, -1)
    x = x.reshape(n, -1)
    for m, a in enumerate(binomial):
        count = n - m
        diagonal = a * np.exp(pref + q[m:] - qt[:count])
        if transpose:
            y[:count] += diagonal[:, None] * x[m:]
        else:
            y[m:] += diagonal[:, None] * x[:count]
    return y
