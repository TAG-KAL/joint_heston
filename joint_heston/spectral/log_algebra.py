"""Finite two-sided Laguerre coordinates and Gaussian translation sequences (C.12)."""

from collections import OrderedDict
from functools import cached_property, lru_cache, wraps
from threading import RLock
from time import perf_counter

import numpy as np
from scipy.fft import fft, ifft, irfft, rfft
from scipy.linalg import hankel, toeplitz
from scipy.special import erfcx, roots_hermitenorm, roots_legendre

from .gaussian_banded import gaussian_banded_half, truncated_laplace_scores


class _BasisTables:
    """Read-only numerical data shared by solvers with the same log basis."""

    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = RLock()

    def get(self, key, build):
        # Nested construction is possible, e.g. D2 also needs the reflector.
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][0]
            value = build()
            arrays = value if isinstance(value, tuple) else (value,)
            size = sum(array.nbytes for array in arrays)
            for array in arrays:
                array.setflags(write=False)
            budget = 4 * 1024**2
            if size <= budget:
                while self.bytes + size > budget:
                    _, (_, removed) = self.entries.popitem(last=False)
                    self.bytes -= removed
                self.entries[key] = value, size
                self.bytes += size
            return value


@lru_cache(maxsize=8)
def _basis_tables(basis_type, n, scale):
    return _BasisTables()


def shared_basis_property(build):
    @wraps(build)
    def read(self):
        return self._tables.get(build, lambda: build(self))

    return cached_property(read)


class ContinuousLaguerre:
    """Apply the Householder basis used by the one-row LAPACK null space."""

    @property
    def _tables(self):
        return _basis_tables(type(self), self.n, self.scale)

    @shared_basis_property
    def reflector(self):
        normal = np.repeat([1.0, -1.0], self.n) / np.sqrt(2 * self.n)
        normal[0] += 1
        return normal / np.linalg.norm(normal)

    def _reflect(self, x):
        w = self.reflector
        flat = x.reshape(len(w), -1)
        return (flat - 2 * w[:, None] * (w @ flat)).reshape(x.shape)

    def lift(self, x):
        x = np.asarray(x)
        return self._reflect(np.concatenate((np.zeros_like(x[:1]), x)))

    def restrict(self, x):
        return self._reflect(np.asarray(x))[1:]

    def project_matrix(self, raw):
        return self.restrict(self.restrict(raw).T).T

    @shared_basis_property
    def T(self):
        return self.lift(np.eye(self.dim))

    def raw_derivative(self, x, transpose=False):
        halves = np.asarray(x).reshape(2, self.n, -1)
        sums = (
            np.cumsum(halves, axis=1)
            if transpose
            else np.cumsum(halves[:, ::-1], axis=1)[:, ::-1]
        )
        values = self.scale * (sums - 0.5 * halves)
        values[0] *= -1
        return values.reshape(x.shape)

    def differentiate(self, x, order=1):
        raw = self.raw_derivative(self.lift(x))
        if order == 2:
            raw = -self.raw_derivative(raw, transpose=True)
        elif order != 1:
            raise ValueError("Derivative order must be one or two")
        return self.restrict(raw)

    @shared_basis_property
    def raw_D(self):
        return self.raw_derivative(np.eye(2 * self.n))

    @shared_basis_property
    def D1(self):
        return self.differentiate(np.eye(self.dim))

    @shared_basis_property
    def D2(self):
        return self.differentiate(np.eye(self.dim), 2)

    @shared_basis_property
    def boundary_vector(self):
        normal = np.repeat([1.0, -1.0], self.n) / np.sqrt(2 * self.n)
        return self.restrict(self.raw_derivative(normal, transpose=True))

    @shared_basis_property
    def frequencies(self):
        k = np.arange(1, self.n)
        first = -0.5j * self.scale / np.tan(np.pi * k / (2 * self.n))
        # The real skew derivative has conjugate pairs. Evaluating cotangent
        # again near pi loses accuracy in the largest positive frequencies.
        return np.r_[first, 0j, first[::-1].conj()]

    @shared_basis_property
    def boundary_modes(self):
        k = np.arange(1, 2 * self.n)
        return np.where(k % 2, -1.0, 1.0) * (self.scale / 2 + self.frequencies)

    @shared_basis_property
    def weak_spectrum(self):
        even = np.pi * (2 * np.arange(self.n) + 1) / (4 * self.n)
        odd = np.pi * np.arange(1, self.n) / (2 * self.n)
        return (0.5 * self.scale / np.tan(np.r_[odd, even])) ** 2

    def to_modes(self, x):
        raw = self.lift(x)
        raw[self.n :] = -raw[self.n :][::-1]
        return fft(raw, axis=0, norm="ortho")[1:]

    def from_modes(self, x):
        raw = ifft(np.concatenate((np.zeros_like(x[:1]), x)), axis=0, norm="ortho")
        raw[self.n :] = -raw[self.n :][::-1]
        return self.restrict(raw)


@lru_cache(maxsize=16)
def gaussian_hermite_rule(order):
    nodes, weights = roots_hermitenorm(order)
    weights /= np.sqrt(2 * np.pi)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def laguerre_functions(count, x, *, extended=False):
    """e^(-x/2) L_j(x), by recurrence simultaneously on all grid points."""
    x = np.asarray(x)
    # Extended exponent range keeps the seed representable at large translations.
    dtype = np.longdouble if extended or np.any(x > 1000) else float
    x = x.astype(dtype, copy=False)
    values = np.empty((count, *x.shape), dtype=dtype)
    values[0] = np.exp(-x / 2)
    values[1] = (1 - x) * values[0]
    for j in range(1, count - 1):
        values[j + 1] = ((2 * j + 1 - x) * values[j] - j * values[j - 1]) / (j + 1)
    return values if extended else values.astype(float, copy=False)


def translation_blocks(positive, negative):
    n = len(positive) // 2
    ap = np.diff(positive[:n], prepend=0.0)
    am = np.diff(negative[:n], prepend=0.0)
    diagonal = ap[0] + am[0]
    upper = np.r_[diagonal, ap[1:]]
    lower = np.r_[diagonal, am[1:]]
    return lower, upper, -np.diff(positive), -np.diff(negative)


_translation_backends = {}


class LaguerreTranslation:
    """One translation (or integrated law), reusable on one or many RHS."""

    def __init__(self, log, positive, negative):
        self.log = log
        self.positive, self.negative = positive, negative
        self.blocks = translation_blocks(positive, negative)

    @cached_property
    def transpose(self):
        return LaguerreTranslation(self.log, self.negative, self.positive)

    def raw_matrix(self):
        lower, upper, bp, bm = self.blocks
        n = self.log.n
        A = toeplitz(lower, upper)
        return np.block(
            [[A, hankel(bm[:n], bm[n - 1 :])], [hankel(bp[:n], bp[n - 1 :]), A.T]]
        )

    @cached_property
    def matrix(self):
        return self.log.project_matrix(self.raw_matrix())

    def displacement(self):
        """Return q,r,c with [Dx,J] = q r.T + c q.T in continuous coordinates.

        q is the boundary vector, r the row generator paired with q on the
        left and c the column generator paired with q on the right.
        """
        n = self.log.n
        lower, upper, bp, bm = self.blocks
        rows = np.cumsum(lower) + np.cumsum(upper)[::-1] - lower[0]

        def hankel_sums(sequence):
            partial = np.r_[0.0, np.cumsum(sequence)]
            return partial[n:] - partial[:-n]

        p, m = hankel_sums(bp), hankel_sums(bm)
        column = np.r_[rows - m, p - rows[::-1]] / np.sqrt(2 * n)
        row = np.r_[rows[::-1] - p, m - rows] / np.sqrt(2 * n)
        return (
            self.log.boundary_vector,
            self.log.restrict(row),
            self.log.restrict(column),
        )

    def cayley_diagonal(self):
        """Quadratic forms of the raw translation on the geometric eigenvectors."""
        n = self.log.n
        lower, upper, bp, bm = self.blocks

        def diagonal(col, row):
            # Each diagonal contributes its length times its Fourier phase.
            return ifft(
                np.r_[np.arange(n, 0, -1) * row, 0, np.arange(1, n) * col[:0:-1]]
            )[1:]

        main = diagonal(lower, upper)
        # After reversing and negating the negative half, all four blocks
        # are Toeplitz. Cross-block phases acquire the half-period shift.
        cross = diagonal(bm[n - 1 :], bm[n - 1 :: -1]) + diagonal(
            bp[n - 1 :: -1], bp[n - 1 :]
        )
        return 2 * main - (-1.0) ** np.arange(1, 2 * n) * cross

    def cayley_matrix(self):
        """Reconstruct the off-diagonal jump coupling from displacement generators."""
        log = self.log
        _, row, column = self.displacement()
        q, r, c = log.boundary_modes, log.to_modes(row), log.to_modes(column)
        diff = log.frequencies[:, None] - log.frequencies
        result = np.zeros((log.dim, log.dim), complex)
        np.divide(
            q[:, None] * r.conj() + c[:, None] * q.conj(),
            diff,
            out=result,
            where=diff != 0,
        )
        np.fill_diagonal(result, self.cayley_diagonal())
        return result

    @cached_property
    def _symbols(self):
        lower, upper, bp, bm = self.blocks
        n = self.log.n

        def symbol(col, row):
            return rfft(np.r_[col, 0.0, row[:0:-1]])[:, None]

        return (
            symbol(lower, upper),
            symbol(upper, lower),
            symbol(bp[n - 1 :], bp[n - 1 :: -1]),
            symbol(bm[n - 1 :], bm[n - 1 :: -1]),
        )

    def _fft_action(self, x):
        if np.iscomplexobj(x):
            return self._fft_action(x.real) + 1j * self._fft_action(x.imag)
        n = self.log.n
        pos, neg = np.split(self.log.lift(x).reshape(2 * n, -1), 2)
        A, AT, Bp, Bm = self._symbols

        def transform(v):
            return rfft(v, n=2 * n, axis=0)

        top = irfft(A * transform(pos) + Bm * transform(neg[::-1]), axis=0)[:n]
        bottom = irfft(Bp * transform(pos[::-1]) + AT * transform(neg), axis=0)[:n]
        return self.log.restrict(np.vstack((top, bottom))).reshape(x.shape)

    def apply(self, x, method="auto"):
        x = np.asarray(x)
        if x.ndim not in (1, 2) or x.shape[0] != self.log.dim:
            raise ValueError("Expected log basis coefficients along the first axis")
        # The crossover depends on shape and memory layout, not the jump law.
        key = (self.log.n, x.shape, x.strides, x.dtype)
        if method == "auto" and self.log.dim**2 * 8 > 32 * 1024**2:
            method = "fft"

        if method == "auto" and key not in _translation_backends:
            # Measure warm applications for this actual RHS layout.
            for choice in ("dense", "fft"):
                self.apply(x, choice)
            times = {}
            for choice in ("dense", "fft"):
                start = perf_counter()
                for _ in range(3):
                    self.apply(x, choice)
                times[choice] = perf_counter() - start
            if len(_translation_backends) >= 64:
                _translation_backends.pop(next(iter(_translation_backends)))
            _translation_backends[key] = min(times, key=times.get)
        if method == "auto":
            method = _translation_backends[key]
        if method == "dense":
            return self.matrix @ x
        if method == "fft":
            return self._fft_action(x)
        raise ValueError("Unknown translation backend")


@lru_cache(maxsize=8)
def _legendre_rule(order):
    return roots_legendre(order)


def _real_rule(n, scale, lo, hi, order):
    t, w = _legendre_rule(order)
    y = lo + (hi - lo) * (1 + t) / 2
    B = laguerre_functions(2 * n, scale * y) * ((hi - lo) * w / 2)
    return y, B


# Limit retained basis matrices to 32 x 1 MiB. Larger work grids are transient.
_cached_real_rule = lru_cache(maxsize=32)(_real_rule)


def _normal_density(u):
    return np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)


def _unscale_scores(scores, sigma):
    # Sequential division also works when sigma**2 exceeds binary64 range.
    result = scores.copy()
    with np.errstate(over="raise", invalid="raise"):
        result[:, 1:] /= sigma
        result[:, 3:] /= sigma
    return result


def _basis_derivatives(mean, scale, order):
    derivatives = [mean]
    for _ in range(order):
        previous = derivatives[-1]
        # The j-th Laguerre function differentiates into orders 0 to j.
        derivatives.append(-scale * (np.cumsum(previous) - 0.5 * previous))
    return derivatives


def gaussian_mark_powers(mean, scale, mu, sigma):
    """Half-line expectations weighted by 1, Z and Z², Z = (Y-mu)/sigma.

    Gaussian integration by parts moves the derivatives onto Laguerre functions.
    The density at zero supplies the half-line boundary terms.
    """
    m = mu / sigma
    c, d1, d2 = _basis_derivatives(mean, scale, 2)
    first = sigma * d1
    second = c + sigma * (sigma * d2)
    if abs(m) < 40:
        boundary = _normal_density(m)
        first = first + boundary
        second = second - boundary * (sigma * scale * (np.arange(len(c)) + 0.5) + m)
    return np.column_stack((c, first, second))


def _narrow_scores(mean, scale, mu, sigma):
    """Gaussian integration by parts, including the boundary derivatives."""
    m = mu / sigma
    f0, f1, f2, f3 = _basis_derivatives(np.ones_like(mean), scale, 3)
    boundary = _normal_density(m) / sigma if abs(m) < 40 else 0
    c, d1, d2, d3, d4 = _basis_derivatives(mean, scale, 4)
    result = np.column_stack((c, d1, sigma * d2, d2, sigma * d3, d2 + sigma**2 * d4))
    if boundary:
        # Combine boundary terms before evaluation, especially in d_sigma².
        result[:, 1] += boundary * f0
        result[:, 2] += boundary * (sigma * f1 - m * f0)
        result[:, 3] += boundary * (f1 - m / sigma * f0)
        result[:, 4] += boundary * (sigma * f2 - m * f1 + (m * m - 1) / sigma * f0)
        result[:, 5] += boundary * (
            sigma**2 * f3 - m * sigma * f2 + m * m * f1 + (2 * m - m**3) / sigma * f0
        )
    return result


def _narrow_half(n, scale, mu, sigma, tol, derivatives):
    """Use Gaussian integration by parts to avoid dividing roundoff by sigma².

    d_mu^k E[1_{Y>0} f(Y)] integrates the kth Laguerre derivative, plus
    the density and its first k-1 mean derivatives evaluated at the boundary.
    The Gaussian heat equation gives d_sigma = sigma*d_mu².
    """
    m = mu / sigma
    left = max(-18.0, -m)
    last = None
    for order in (32, 64, 128, 256, 512, 1024, 2048):
        t, w = _legendre_rule(order)
        u = left + (18 - left) * (1 + t) / 2
        y = np.longdouble(mu) + np.longdouble(sigma) * u.astype(np.longdouble)
        basis = laguerre_functions(2 * n, scale * y, extended=True)
        mean = basis @ ((18 - left) / 2 * w * _normal_density(u))
        result = (
            _narrow_scores(mean, scale, mu, sigma) if derivatives else mean[:, None]
        )
        if last is not None and np.all(
            np.abs(result - last) <= tol * np.maximum(1, np.abs(result))
        ):
            if np.max(abs(result)) > np.finfo(float).max:
                raise ArithmeticError("Gaussian score exceeds floating-point range")
            return np.asarray(result, dtype=float)
        last = result
    raise ArithmeticError("Narrow Gaussian Laguerre quadrature did not converge")


def _real_half(n, scale, mu, sigma, tol, derivatives):
    # Snap the integration interval to a reusable dyadic physical grid.
    # The absolute Gaussian tail weighted by any of the six score
    # polynomials outside 18 standard deviations is below 1e-65.
    if mu / sigma <= -18:
        return np.zeros((2 * n, 6 if derivatives else 1))
    if (2 * n) * scale * sigma < 0.1:
        return _narrow_half(n, scale, mu, sigma, tol, derivatives)
    # Bound the Laguerre tail even when the Gaussian is so broad that a
    # dyadic Gaussian interval would overflow the physical coordinate range.
    degree = 2 * n - 1
    x_limit = (
        2 * np.sqrt(degree) + np.sqrt(4 * degree + 2 * (np.log(64) - np.log(tol)))
    ) ** 2
    basis_extent = x_limit / scale
    if sigma >= basis_extent:
        lo, hi = 0.0, basis_extent
    else:
        width = 2.0 ** (np.floor(np.log2(sigma)) + 3)
        lo = max(0.0, width * np.floor(mu / width - 18 * sigma / width))
        hi = width * np.ceil(mu / width + 18 * sigma / width)
        if lo == 0:
            # Share the dyadic extent across both halves and nearby laws.
            hi = 2.0 ** np.ceil(np.log2((mu + 18 * sigma) * scale)) / scale
        hi = min(hi, basis_extent)
    if hi <= lo:
        return np.zeros((2 * n, 6 if derivatives else 1))
    last = None
    for order in (32, 64, 128, 256, 512, 1024, 2048):
        rule = _cached_real_rule if 8 * (2 * n + 1) * order <= 1024**2 else _real_rule
        y, B = rule(n, scale, lo, hi, order)
        u = (y - mu) / sigma
        g = _normal_density(u) / sigma
        if derivatives:
            u2 = u * u
            weights = np.stack(
                (np.ones_like(u), u, u2 - 1, u2 - 1, u * (u2 - 3), u2 * (u2 - 5) + 2),
                axis=1,
            )
            coeff = B @ (g[:, None] * weights)
        else:
            coeff = (B @ g)[:, None]
        # Check each dimensionless score independently before undoing sigma scaling.
        if last is not None and np.max(abs(coeff - last)) <= tol:
            if not derivatives:
                return coeff
            return _unscale_scores(coeff, sigma)
        last = coeff
    raise ArithmeticError(
        "Gaussian Laguerre value or derivative quadrature did not converge"
    )


@lru_cache(maxsize=16)
def _circle(count, size, radius):
    t = radius * np.exp(2j * np.pi * np.arange(size) / size)
    reciprocal = 1 / (1 - t)
    return (1 + t) * reciprocal / 2, reciprocal, radius ** (-np.arange(count))


def _fft_half(n, scale, mu, sigma, tol, derivatives):
    count = 2 * n
    # Keep radial coefficient amplification bounded as M increases.
    radius = np.exp(-2.0 / count)
    size = 1 << (2 * count - 1).bit_length()
    last = None
    for _ in range(7):
        cayley, reciprocal, radial = _circle(count, size, radius)
        s = scale * cayley
        u = (sigma * s - mu / sigma) / np.sqrt(2.0)
        g0 = np.exp(-0.5 * (mu / sigma) ** 2) / np.sqrt(2 * np.pi)
        F = np.empty_like(s)
        pos = u.real >= 0
        F[pos] = np.sqrt(np.pi / 2) * g0 * erfcx(u[pos])
        F[~pos] = np.exp(-mu * s[~pos] + 0.5 * (sigma * s[~pos]) ** 2) - np.sqrt(
            np.pi / 2
        ) * g0 * erfcx(-u[~pos])
        moments = (
            truncated_laplace_scores(F, sigma * s, mu / sigma, g0)
            if derivatives
            else F[:, None]
        )
        values = moments * reciprocal[:, None]
        c = (fft(values, axis=0)[:count] / size) * radial[:, None]
        outer = (1 + radius) / 2
        ratio = (radius / outer) ** size
        # Cauchy bound with E|dimensionless Gaussian score| <= 16.
        alias = 16 / (1 - outer) * outer ** (1 - count) * ratio / (1 - ratio)
        if (
            alias < tol
            and last is not None
            and np.max(abs(c - last)) < tol
            and np.max(abs(c.imag)) < tol
        ):
            if not derivatives:
                return c.real
            if count * scale * sigma < 0.1:
                # At tiny sigma the physical second derivatives amplify FFT
                # roundoff by 1/sigma². Differentiate the extracted values in
                # Laguerre coordinates, with the same Gaussian boundary terms.
                return _narrow_scores(c[:, 0].real, scale, mu, sigma)
            return _unscale_scores(c.real, sigma)
        last = c
        size *= 2
    raise ArithmeticError("Gaussian contour coefficients did not converge")


def _banded_half(n, scale, mu, sigma, tol, derivatives):
    try:
        return gaussian_banded_half(
            2 * n, scale, mu, sigma, tol=tol, derivatives=derivatives
        )[0]
    except ArithmeticError:
        return _real_half(n, scale, mu, sigma, tol, derivatives)


# Score results by law, so a later value-only request reuses their first column.
_score_sequences = OrderedDict()


def gaussian_sequences(
    n, scale, mu, sigma, method="real", tol=5e-13, *, derivatives=True
):
    """Return two read-only arrays with values and optional Gaussian score columns.

    With derivatives enabled the column order is value, mu, sigma, mu-mu,
    mu-sigma and sigma-sigma. Value-only pricing requests one column and
    reuses the value column of a cached score computation for the same law.
    """
    key = (n, scale, mu, sigma, method, tol)
    if not derivatives:
        scores = _score_sequences.get(key)
        if scores is not None:
            return tuple(half[:, :1] for half in scores)
        return _gaussian_sequences(*key, False)
    result = _gaussian_sequences(*key, True)
    _score_sequences[key] = result
    _score_sequences.move_to_end(key)
    while len(_score_sequences) > 16:
        _score_sequences.popitem(last=False)
    return result


def _clear_gaussian_sequences():
    _score_sequences.clear()
    _gaussian_sequences.cache_clear()


@lru_cache(maxsize=16)
def _gaussian_sequences(n, scale, mu, sigma, method, tol, derivatives):
    if n < 1 or not np.isfinite(scale) or scale <= 0 or not (0 < tol < 1):
        raise ValueError("Invalid Laguerre basis or convergence tolerance")
    if not np.isfinite([mu, sigma]).all() or sigma <= 0:
        raise ValueError(
            "A finite Gaussian with positive standard deviation is required"
        )
    backends = {"real": _real_half, "fft": _fft_half, "banded": _banded_half}
    if method not in backends:
        raise ValueError("Expected a real, fft or banded integrated Gaussian backend")
    half = backends[method]
    plus = half(n, scale, mu, sigma, tol, derivatives)
    minus = plus if mu == 0 else half(n, scale, -mu, sigma, tol, derivatives)
    if derivatives:
        minus = minus * np.array([1, -1, 1, 1, -1, 1])
    if not np.isfinite(plus).all() or not np.isfinite(minus).all():
        raise ArithmeticError(
            "Gaussian coefficient or score exceeds floating-point range"
        )
    plus.setflags(write=False)
    minus.setflags(write=False)
    return plus, minus


gaussian_sequences.cache_clear = _clear_gaussian_sequences
gaussian_sequences.cache_info = _gaussian_sequences.cache_info
