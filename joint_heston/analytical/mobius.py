"""C.8 scalar Möbius reference."""

import cmath
import math
from functools import lru_cache
from operator import index

import numpy as np

from ..admissibility import riccati_horizon


class ReferenceError(RuntimeError):
    pass


def scalar_matrix(alpha, b, c):
    return np.array([[b, c], [-alpha, 0]], complex)


def _scaled_hyperbolics(alpha, b, c, t):
    """Return (d, ch, sh, log_scale) with cosh(dt/2) = e^{dt/2} ch, 2 sinh(dt/2)/d = e^{dt/2} sh.

    The root d is taken with Re d >= 0. Every function used here is even in d,
    so the sign choice is free, and then |exp(-d t)| <= 1. All exponential
    growth sits in the scalar log_scale = (b + d) t / 2. ``t`` may be an array.
    """
    d = np.sqrt(complex(b * b - 4 * alpha * c))
    if d.real < 0:
        d = -d
    t = np.asarray(t, float)
    dt = d * t
    E = np.exp(-dt)
    ch = (1 + E) / 2
    small = np.abs(dt) < 1e-6
    # (1 - e^{-dt}) / d, with its series near d t = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(small, t * (1 - dt / 2 + dt * dt / 6), -np.expm1(-dt) / d)
    return d, ch, sh, (b + d) * t / 2


def scaled_propagator(alpha, b, c, t):
    """Return (M_n, log_scale) with exp(t A) = exp(log_scale) * M_n, M_n = O(1)."""
    A = scalar_matrix(alpha, b, c)
    _, ch, sh, log_scale = _scaled_hyperbolics(alpha, b, c, t)
    return ch * np.eye(2) + sh * (A - b / 2 * np.eye(2)), complex(log_scale)


def scalar_propagator(alpha, b, c, t):
    M, log_scale = scaled_propagator(alpha, b, c, t)
    return np.exp(log_scale) * M


def _log1pexp(x):
    """Principal log(1 + e^x), evaluated without overflow for large Re x."""
    if x.real > 0:
        return x + cmath.log(1 + cmath.exp(-x))
    e = cmath.exp(x)
    return cmath.log(1 + e) if abs(e) > 1e-4 else complex(np.log1p(e))


def _scalar_hyperbolics(d, s):
    """Scalar (ch, sh) of _scaled_hyperbolics at one time s, for a given root d."""
    ds = d * s
    E = cmath.exp(-ds)
    if abs(ds) < 1e-6:
        return (1 + E) / 2, s * (1 - ds / 2 + ds * ds / 6)
    return (1 + E) / 2, -complex(np.expm1(-ds)) / d


def _base_log_branch(d, g, R, alpha, t):
    """Continuous log of base_n(s) = [(d - g) + (d + g) e^{-ds}] / (2d) at s = t.

    With r = (d + g)/(d - g) and the straight line zeta(s) = log r - d s,
    base_n = (1 + e^zeta) / (1 + e^zeta(0)). The function zeta + log(1 + e^-zeta)
    is continuous for Re zeta > 0 and log(1 + e^zeta) for Re zeta <= 0. Since
    Re d >= 0, Re zeta is nonincreasing and the path changes chart at most once,
    at s_c with Re zeta(s_c) = 0, where the two charts differ by exactly
    2 pi i round(Im zeta(s_c) / 2 pi).

    Also returns the time in [0, t] of closest approach to the nearest zero of
    base_n (the lattice zeta = i pi (2m + 1)), or None. The caller keeps only the
    branch and takes the modulus from the stable hyperbolic form.
    """
    # d -/+ g with the cancelling one through (d - g)(d + g) = -4 alpha R.
    plus, minus = d + g, d - g
    if abs(minus) < abs(plus):
        minus = -4 * alpha * R / plus
    else:
        plus = -4 * alpha * R / minus
    if minus == 0:
        return -d * t, None
    if plus == 0:
        return 0j, None
    z0 = cmath.log(plus) - cmath.log(minus)  # any branch of log r gives the same result
    z1 = z0 - d * t
    if d.real > 0:
        phase = (z0 - d * (z0.real / d.real)).imag  # Im zeta where Re zeta = 0
    else:
        phase = (z0 - d * t / 2).imag
    jump = 0
    if z0.real > 0 and z1.real <= 0:
        jump = 2j * math.pi * round(phase / (2 * math.pi))
    pole = 1j * math.pi * (2 * math.floor(phase / (2 * math.pi)) + 1)
    near = min(max(((z0 - pole) * d.conjugate()).real / abs(d) ** 2, 0.0), t)
    # base_n(0) = 1, so the constant factor (d - g)/(2d) cancels.
    return _log1pexp(z1) + jump - _log1pexp(z0), near


def scalar_solution(alpha, b, c, p, t):
    if t == 0:
        return complex(p), 0j
    if all(np.imag(x) == 0 for x in (b, c, p)) and t >= riccati_horizon(
        alpha, float(np.real(b)), float(np.real(c)), float(np.real(p))
    ):
        raise ReferenceError("Real affine Riccati pole")
    # The Möbius denominator is y(s) = e^{bs/2}[cosh(ds/2) - (b/2 + alpha p) 2 sinh(ds/2)/d]
    #                                 = e^{(b+d)s/2} base_n(s), base_n(0) = 1.
    # The linear part of log y is exact and the branch of log base_n is closed
    # form (C.8.3 continuous logarithm), so no path sampling is needed.
    b, c, p, t = complex(b), complex(c), complex(p), float(t)
    d = cmath.sqrt(b * b - 4 * alpha * c)
    if d.real < 0:
        d = -d
    h = b / 2 + alpha * p
    ch, sh = _scalar_hyperbolics(d, t)
    base = ch - h * sh
    smallest = abs(base)
    branch = None
    if abs(d * t) >= 1e-6:
        branch, near = _base_log_branch(d, 2 * h, c + b * p + alpha * p * p, alpha, t)
        if near is not None:
            ch_n, sh_n = _scalar_hyperbolics(d, near)
            smallest = min(smallest, abs(ch_n - h * sh_n))
    # Below |d t| = 1e-6, base_n is (1 - ds/2)(1 - g s/2) up to O((dt)^2): a
    # segment from 1 whose principal logarithm is continuous unless it meets 0.
    if not (np.isfinite(base) and smallest >= 1e-13):
        raise ReferenceError("Ill-conditioned affine denominator")
    logy = (b + d) * t / 2 + cmath.log(base)
    if branch is not None:
        logy += 2j * math.pi * round((branch.imag - cmath.phase(base)) / (2 * math.pi))
    D = ((ch + b / 2 * sh) * p + c * sh) / base
    return D, logy


def affine(P, c, p, t):
    D = []
    C = t * c.j
    for i, f in enumerate(P.factors):
        d, l = scalar_solution(f.alpha, c.b[i], c.c[i], p[i], t)
        D.append(d)
        C -= f.k * l
    return C, np.array(D)


@lru_cache(maxsize=128)
def _endpoint_parameters(factor, b, c, time):
    """Two-endpoint Möbius scalars, using the continued stationary transform."""
    if time < 0 or not np.isfinite(time):
        raise ValueError("Expected a finite nonnegative endpoint duration")
    if time == 0:
        return 0.0, 0.0, 1.0, 1.0
    if c == 0 and b == -factor.kappa_p:
        return 0.0, 0.0, np.exp(-factor.kappa_p * time), 1.0
    # Scaled entries: the common factor exp(log_scale) cancels in P and Q, and
    # exp(b t) / G**2 = exp(b t - 2 log_scale) / G_n**2 = exp(-d t) / G_n**2.
    (A, B), (L, F) = scaled_propagator(factor.alpha, b, c, time)[0]
    s, k = factor.s, factor.k
    G = F - s * B
    end, logF = scalar_solution(factor.alpha, b, c, 0.0, time)
    if (1 - s * end).real <= 0:
        raise ReferenceError(
            "Endpoint transform is outside the stationary integral domain"
        )
    P, Q = 1 + (L - s * A) / (s * G), s * B / G
    d, *_ = _scaled_hyperbolics(factor.alpha, b, c, time)
    delta = np.exp(-d * time) / G**2
    scalar = np.exp(-k * (logF + np.log1p(-s * end)))
    return -P, Q, delta, scalar


def _raising_diagonals(k, xi, cutoff):
    """Subdiagonals of exp(xi R), generated without factorial ratios."""
    weights = np.ones(cutoff, complex)
    yield 0, weights
    if xi == 0:
        return
    j = np.arange(cutoff)
    raising = np.sqrt(j * (j + k - 1))
    for offset in range(1, cutoff):
        weights = (xi / offset) * raising[offset:] * weights[:-1]
        yield offset, weights


def endpoint_factors(factor, b, c, time, cutoff):
    """End-mode by start-mode factors and the continued stationary scalar."""
    if cutoff < 1:
        raise ValueError("Expected a positive endpoint cutoff")
    left, right, delta, scalar = _endpoint_parameters(factor, b, c, time)
    indices = np.arange(cutoff)

    def triangular(xi):
        matrix = np.zeros((cutoff, cutoff), complex)
        with np.errstate(over="raise", invalid="raise"):
            try:
                for offset, weights in _raising_diagonals(factor.k, xi, cutoff):
                    rows = indices[offset:]
                    matrix[rows, rows - offset] = weights
            except FloatingPointError as exc:
                raise ReferenceError(
                    "Unscaled endpoint factor exceeds floating-point range. "
                    "Use endpoint_action for the scaled product."
                ) from exc
        return matrix

    return triangular(left), delta**indices, triangular(right), scalar


def endpoint_action(factor, b, c, time, terminal):
    """Apply the backward projected continuum transition along axis zero.

    Absorb the middle diagonal into the two triangular factors and stream
    their rows. The only extra storage beyond the RHS-shaped arrays is linear
    in the variance cutoff. Trailing axes index independent terminal functions.
    """
    X = np.asarray(terminal)
    if X.ndim == 0 or X.shape[0] == 0:
        raise ValueError("Expected a nonempty terminal variance axis")
    n = X.shape[0]
    left, right, delta, scalar = _endpoint_parameters(factor, b, c, time)
    if left == 0 and right == 0:
        weights = scalar * delta ** np.arange(n)
        return X * weights.astype(complex).reshape((n,) + (1,) * (X.ndim - 1))

    # For L(xi) diag(rho**j), the row growth is governed by |xi|+|rho|.
    # Equalize these two growth factors under rho_left*rho_right = delta.
    # The larger root avoids subtraction of nearly equal magnitudes.
    diff = abs(left) - abs(right)
    root = (abs(diff) + np.hypot(diff, 2 * np.sqrt(abs(delta)))) / 2
    small = delta / root if root else 0.0
    rho_left, rho_right = (small, root) if diff >= 0 else (root, small)
    j = np.arange(1, n)
    norm = np.sqrt((j + factor.k - 1) / j)

    def rows(xi, rho):
        # Scaled Pascal recurrence. Entries from row i-1 combine with
        # identical phases, and no unscaled triangular power is constructed.
        row = np.ones(1, complex)
        yield row
        for i, scale in enumerate(norm, start=1):
            previous = row
            row = np.empty(i + 1, complex)
            row[:-1] = (scale * xi) * previous
            row[-1] = 0
            row[1:] += (scale * rho) * previous / norm[:i]
            yield row

    columns = X.reshape(n, -1)
    tmp = np.zeros_like(columns, dtype=np.result_type(columns, complex))
    for i, row in enumerate(rows(left, rho_left)):
        tmp[: i + 1] += row[:, None] * columns[i]
    result = np.empty_like(tmp)
    for i, row in enumerate(rows(right, rho_right)):
        result[i] = row @ tmp[: i + 1]
    return (scalar * result).reshape(X.shape)


def endpoint_kernel(factor, b, c, time, cutoff, *, start_modes=None):
    """Projected continuum kernel in backward orientation (start mode, end mode).

    C.13.13b evaluated in dependency order. The marginal transform is included
    in the first coefficient. A rectangular result can include an omitted row.
    """
    n = index(cutoff)
    m = n if start_modes is None else index(start_modes)
    if min(m, n) < 1:
        raise ValueError("Expected positive endpoint cutoffs")
    left, right, delta, scalar = _endpoint_parameters(factor, b, c, time)
    z = delta - left * right  # delta = Z - P Q, left = -P
    kernel = np.zeros((m, n), complex)
    kernel[0, 0] = scalar
    if left == 0 and right == 0:
        j = np.arange(min(m, n))
        kernel[j, j] = scalar * delta**j
        return kernel
    from ..spectral import recurrences

    ratio = recurrences.adjacent_ratios(factor.k, max(m, n) - 1, reciprocal=True)
    kernel[0, :] = np.cumprod(np.r_[scalar, left * ratio[: n - 1]])
    kernel[:, 0] = np.cumprod(np.r_[scalar, right * ratio[: m - 1]])
    for level in range(2, m + n - 1):
        start = np.arange(max(1, level - n + 1), min(m, level))
        end = level - start
        # Both neighbours and the cross term belong to earlier antidiagonals.
        inv = 1 / ratio[start - 1]
        kernel[start, end] = right * inv * kernel[start - 1, end] + ratio[end - 1] * (
            z * inv * kernel[start - 1, end - 1] + left * kernel[start, end - 1]
        )
    if not np.isfinite(kernel).all():
        raise ReferenceError(
            "Endpoint coefficient recurrence exceeded floating-point range"
        )
    return kernel


def endpoint_boundary_correction(factor, b, c, time, cutoff, *, rtol=1e-11, atol=1e-13):
    """Integrate the rank-one source K_N - exp(t G_N) in backward orientation."""
    from scipy.integrate import quad_vec
    from scipy.sparse.linalg import expm_multiply

    from ..spectral.canonical_bands import CanonicalBands

    n = index(cutoff)
    if (
        n < 1
        or time < 0
        or not np.isfinite([time, rtol, atol]).all()
        or min(atol, rtol) <= 0
    ):
        raise ValueError("Invalid boundary correction cutoff, duration or tolerance")
    upper = (b + factor.kappa_p + c * factor.s) * np.sqrt(n * (n + factor.k - 1))
    if upper == 0 or time == 0:
        return np.zeros((n, n), complex)
    bands = CanonicalBands.from_factor(factor, b, c, n)
    G = bands.sparse()
    edge = np.zeros(n, complex)
    edge[-1] = upper

    def source(s):
        row = endpoint_kernel(factor, b, c, s, n, start_modes=n + 1)[-1]
        dt = time - s
        propagated = expm_multiply(dt * G, edge, traceA=dt * bands.diagonal.sum())
        return np.outer(propagated, row)

    correction, error, info = quad_vec(
        source, 0, time, epsabs=atol, epsrel=rtol, full_output=True
    )
    if (
        not info.success
        or not np.isfinite(correction).all()
        or error > max(atol, rtol * np.linalg.norm(correction))
    ):
        raise ArithmeticError(
            "Endpoint boundary integral failed its quadrature tolerance"
        )
    return correction
