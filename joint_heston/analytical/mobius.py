"""C.8 scalar Möbius reference."""

from functools import lru_cache
from operator import index

import numpy as np

from ..admissibility import riccati_horizon


class ReferenceError(RuntimeError):
    pass


def scalar_matrix(alpha, b, c):
    return np.array([[b, c], [-alpha, 0]], complex)


def scalar_propagator(alpha, b, c, t):
    A = scalar_matrix(alpha, b, c)
    delta = np.sqrt(complex(b * b - 4 * alpha * c))
    x = delta * t / 2
    if abs(x) < 1e-6:
        sh = t * (1 + x * x / 6 + x**4 / 120)
    else:
        sh = 2 * np.sinh(x) / delta
    return np.exp(b * t / 2) * (np.cosh(x) * np.eye(2) + sh * (A - b / 2 * np.eye(2)))


def scalar_solution(alpha, b, c, p, t):
    if t == 0:
        return complex(p), 0j
    if all(np.imag(x) == 0 for x in (b, c, p)) and t >= riccati_horizon(
        alpha, float(np.real(b)), float(np.real(c)), float(np.real(p))
    ):
        raise ReferenceError("Real affine Riccati pole")
    # Track log continuously from zero; adaptive grid checks phase increments.
    delta = np.sqrt(complex(b * b - 4 * alpha * c))
    n = max(12, int(t * (abs(b) + abs(delta)) * 2) + 1)
    prev = None
    for _ in range(8):
        ts = np.linspace(0, t, n + 1)
        x = delta * ts / 2
        sh = (
            ts * (1 + x * x / 6 + x**4 / 120)
            if abs(delta * t) < 1e-6
            else 2 * np.sinh(x) / delta
        )
        base = np.cosh(x) - (b / 2 + alpha * p) * sh
        if not np.isfinite(base).all() or np.min(abs(base)) < 1e-13:
            raise ReferenceError("Ill-conditioned affine denominator")
        phase = np.unwrap(np.angle(base))
        logy = b * t / 2 + np.log(abs(base[-1])) + 1j * phase[-1]
        if (
            prev is not None
            and abs(logy - prev) < 1e-9
            and np.max(abs(np.diff(phase))) < 0.7
        ):
            break
        prev = logy
        n *= 2
    else:
        raise ReferenceError("Unable to track logarithm branch reliably")
    D = ((np.cosh(x[-1]) + b / 2 * sh[-1]) * p + c * sh[-1]) / base[-1]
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
    (A, B), (L, F) = scalar_propagator(factor.alpha, b, c, time)
    s, k = factor.s, factor.k
    G = F - s * B
    end, logF = scalar_solution(factor.alpha, b, c, 0.0, time)
    if (1 - s * end).real <= 0:
        raise ReferenceError(
            "Endpoint transform is outside the stationary integral domain"
        )
    P, Q = 1 + (L - s * A) / (s * G), s * B / G
    delta = np.exp(b * time) / G**2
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
