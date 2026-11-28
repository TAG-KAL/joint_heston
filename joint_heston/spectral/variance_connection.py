"""Normalized gamma–Laguerre connection recurrences with ordinary k/s jets.

Trailing scalar jet components are (value, k, s, kk, ks, ss).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln, polygamma

from . import recurrences


def _width(order):
    return (1, 3, 6)[order]


def _product(x, y):
    # Ordinary product rule in two variables, including the factors of two.
    a = x[..., 0]
    b = y[..., 0]
    parts = [a * b]
    if x.shape[-1] > 1:
        xk, xs = x[..., 1], x[..., 2]
        yk, ys = y[..., 1], y[..., 2]
        parts.extend((a * yk + xk * b, a * ys + xs * b))
    if x.shape[-1] == 6:
        parts.extend(
            (
                a * y[..., 3] + 2 * xk * yk + x[..., 3] * b,
                a * y[..., 4] + xk * ys + xs * yk + x[..., 4] * b,
                a * y[..., 5] + 2 * xs * ys + x[..., 5] * b,
            )
        )
    return np.stack(parts, axis=-1)


def _binary_scale(x, exponent):
    if np.iscomplexobj(x):
        return np.ldexp(x.real, exponent) + 1j * np.ldexp(x.imag, exponent)
    return np.ldexp(x, exponent)


def _seeds(n, k, s, delta, t, order):
    j = np.arange(n)
    p = _width(order)
    t = t.reshape(-1, 1)
    u = s * t
    a = 1 + u
    K = k + delta
    loga = np.log1p(u)
    # Accumulate the diagonal ratios in log scale. For large st the initial
    # coefficient in a column can underflow while subsequent entries survive.
    diagonal_log_ratio = 0.5 * np.log1p(delta / (k + j[:-1]))
    log_diagonal = 0.5 * (delta * np.log(s) + gammaln(K) - gammaln(k)) + (
        np.r_[0, np.cumsum(diagonal_log_ratio)] - (0.5 * K + j) * loga
    )
    exponent = np.floor(log_diagonal.real / np.log(2.0))
    if not np.isfinite(exponent).all() or np.max(np.abs(exponent)) > 2**30:
        raise ArithmeticError("Variance factor diagonal exceeds exponent range")
    exponent = exponent.astype(np.int32)
    v = np.exp(log_diagonal - exponent * np.log(2.0))
    seed = np.zeros((*v.shape, p), dtype=v.dtype)
    seed[..., 0] = v
    ratio = np.zeros((n, p))
    ratio[:, 0] = recurrences.adjacent_ratios(k, n)
    theta = np.zeros((len(t), p), dtype=v.dtype)
    theta[:, 0] = (u / a).ravel()
    if order:
        ta = t / a
        kdiff = (
            digamma(K)
            - digamma(k)
            + np.r_[0, np.cumsum(-delta / ((k + j[:-1]) * (K + j[:-1])))]
        )
        lk = 0.5 * (kdiff - loga)
        ls = 0.5 * delta / s - (0.5 * K + j) * ta
        seed[..., 1] = v * lk
        seed[..., 2] = v * ls
        ratio[:, 1] = -0.5 * ratio[:, 0] / (k + j)
        theta[:, 2] = (ta / a).ravel()
    if order == 2:
        lkk = 0.5 * (
            polygamma(1, K)
            - polygamma(1, k)
            + np.r_[
                0,
                np.cumsum(
                    delta * (k + K + 2 * j[:-1]) / (((k + j[:-1]) * (K + j[:-1])) ** 2)
                ),
            ]
        )
        seed[..., 3] = v * (lkk + lk**2)
        seed[..., 4] = v * (-0.5 * ta + lk * ls)
        seed[..., 5] = v * (ls**2 - 0.5 * delta / s**2 + (0.5 * K + j) * ta**2)
        ratio[:, 3] = 0.75 * ratio[:, 0] / (k + j) ** 2
        theta[:, 5] = -2 * ta.ravel() * theta[:, 2]
    return seed, exponent, ratio, theta


def _fill_factor(k, delta, current, exponent, ratio, theta, out):
    _, n, p = current.shape
    previous = np.zeros_like(current)
    columns = np.arange(n)
    for m in range(n):
        end = n - m
        cols = columns[:end]
        rows = cols + m
        values = _binary_scale(current, exponent[:, :end, None])
        out[:, :, rows, cols] = values.transpose(2, 0, 1)
        if end == 1:
            break
        rows = rows[:-1]
        current, previous = current[:, :-1], previous[:, :-1]
        # (K_l + m) = k+delta+row. Derivatives are at fixed physical tilt.
        A = -(k + delta + rows)[None, :, None] * theta[:, None, :]
        B = (1 - k - rows)[None, :, None] * theta[:, None, :]
        A[..., 0] += delta - m
        if p > 1:
            A[..., 1] -= theta[:, :1]
            B[..., 1] -= theta[:, :1]
        if p == 6:
            A[..., 4] -= theta[:, 2:3]
            B[..., 4] -= theta[:, 2:3]
        total = _product(A, current)
        if m:
            total += _product(B, _product(ratio[rows - 1], previous))
        following = _product(ratio[rows], total) / (m + 1)
        previous, current = current, following
        largest = np.maximum(
            np.max(abs(current), axis=2), np.max(abs(previous), axis=2)
        )
        shift = np.where(
            (largest > 2.0**300) | ((largest < 2.0**-300) & (largest > 0)),
            np.frexp(largest)[1],
            0,
        )
        if np.any(shift):
            previous = _binary_scale(previous, -shift[..., None])
            current = _binary_scale(current, -shift[..., None])
            exponent[:, : end - 1] += shift


def connection_factor(n, k, s, delta, t, order):
    """Return lower factors plus up to five ordinary derivatives at fixed t."""
    t = np.asarray(t)
    if (
        not np.isfinite([k, s, delta]).all()
        or k <= 0
        or s <= 0
        or k + delta <= 0
        or n < 1
        or order not in (0, 1, 2)
        or t.ndim > 1
        or not np.isfinite(t).all()
        or np.any((s * t).real <= -1)
    ):
        raise ValueError("Multiplication projection not integrable")
    shape = (*t.shape, n, n)
    if t.size == 0:
        return np.empty((_width(order), *shape), dtype=np.result_type(t, float))
    seed, exponent, ratio, theta = _seeds(n, k, s, delta, t, order)
    out = np.zeros((_width(order), t.size, n, n), dtype=seed.dtype)
    _fill_factor(k, delta, seed, exponent, ratio, theta, out)
    if not np.isfinite(out).all():
        raise ArithmeticError("Variance multiplication exceeds finite arithmetic range")
    return out.reshape((_width(order), *shape))


def raise_power(L, k, s, delta, t, order):
    """Right multiply by the lower bidiagonal Cholesky factor of tilted variance."""
    p = _width(order)
    L = L[:p]
    n = L.shape[-1]
    j = np.arange(n)
    t = np.asarray(t)[..., None]
    a = 1 + s * t
    K = k + delta + j

    def entries(value, shape_dependent):
        # Logarithmic derivatives of sqrt(s/a * (k+delta+j)) or sqrt(s/a*(j+1)).
        result = np.zeros((*value.shape, p), dtype=value.dtype)
        result[..., 0] = value
        if p > 1:
            ls = 0.5 / (s * a)
            lk = 0.5 / K if shape_dependent else 0
            result[..., 1] = value * lk
            result[..., 2] = value * ls
            if p == 6:
                result[..., 3] = -value * lk**2
                result[..., 4] = value * lk * ls
                result[..., 5] = -value * ls**2 * (1 + 4 * s * t)
        return result[..., None, :, :]

    diag = entries(np.sqrt(s / a * K), True)
    sub = entries(np.sqrt(s / a * (1 + j)), False)
    factors = L.transpose((*range(1, L.ndim), 0))
    raised = _product(factors, diag)
    raised[..., :-1, :] += _product(factors[..., 1:, :], sub[..., :-1, :])
    return np.ascontiguousarray(np.moveaxis(raised, -1, 0))


def gram_jet(L):
    """Derivatives of L Lᵀ. Complex Laplace nodes use the ordinary transpose."""

    def symmetric_product(A, B):
        one = A @ B.swapaxes(-2, -1)
        return one + one.swapaxes(-2, -1)

    v = L[0]
    gram = [v @ v.swapaxes(-2, -1)]
    if len(L) > 1:
        k, s = L[1:3]
        gram.extend((symmetric_product(v, k), symmetric_product(v, s)))
    if len(L) == 6:
        gram.extend(
            (
                symmetric_product(v, L[3]) + 2 * (k @ k.swapaxes(-2, -1)),
                symmetric_product(v, L[4]) + symmetric_product(k, s),
                symmetric_product(v, L[5]) + 2 * (s @ s.swapaxes(-2, -1)),
            )
        )
    if any(not np.isfinite(value).all() for value in gram):
        raise ArithmeticError("Variance multiplication exceeds finite arithmetic range")
    return gram


@dataclass
class MultiplicationJet:
    """Ordinary derivatives of the projected multiplier in physical k, s and t."""

    value: np.ndarray
    k: np.ndarray | None = None
    s: np.ndarray | None = None
    kk: np.ndarray | None = None
    ks: np.ndarray | None = None
    ss: np.ndarray | None = None
    t: np.ndarray | None = None
    kt: np.ndarray | None = None
    st: np.ndarray | None = None
    tt: np.ndarray | None = None

    def _combine(self, partials, weights):
        terms = [
            v * np.asarray(w)[..., None, None]
            for v, w in zip(partials, weights)
            if np.any(w)
        ]
        return sum(terms) if terms else np.zeros_like(self.value)

    def first(self, direction):
        return self._combine((self.k, self.s, self.t), direction)

    def mixed(self, x, y):
        k, s, t = x
        h, q, u = y
        weights = (k * h, k * q + s * h, s * q, k * u + t * h, s * u + t * q, t * u)
        partials = (self.kk, self.ks, self.ss, self.kt, self.st, self.tt)
        return self._combine(partials, weights)


def multiplication_family(n, k, s, deltas, t, order, tilt_order=0):
    """Share base factors across neighboring integer powers and derivatives in t."""
    deltas = tuple(deltas)
    if order not in (0, 1, 2) or tilt_order not in range(order + 1):
        raise ValueError("Expected 0 <= tilt_order <= order <= 2")
    required = {}
    for d in deltas:
        for j in range(tilt_order + 1):
            required[d + j] = max(required.get(d + j, 0), order - j)
    grams = {}
    L = None
    last = None
    for power in sorted(required, key=lambda d: (d % 1, d)):
        target = required[power]
        if last is not None and power == last + 1 and len(L) >= _width(target):
            L = raise_power(L, k, s, last, t, target)
        else:
            L = connection_factor(n, k, s, power, t, target)
        grams[power] = gram_jet(L)
        last = power
    result = []
    for d in deltas:
        jet = MultiplicationJet(*grams[d])
        if tilt_order:
            jet.t = -grams[d + 1][0]
            if order == 2:
                jet.kt, jet.st = (-v for v in grams[d + 1][1:3])
            if tilt_order == 2:
                jet.tt = grams[d + 2][0]
        result.append(jet)
    return result
