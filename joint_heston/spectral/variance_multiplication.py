"""Finite gamma–Laguerre multiplication factors and their shape derivatives (C.13)."""

from functools import lru_cache

import numpy as np
from scipy.linalg import blas, lapack, matmul_toeplitz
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


# Measured crossovers (single-threaded BLAS): the cached dense operators win
# below these cutoffs; above them the banded solve and the FFT Toeplitz
# recursion are faster.
_DENSE_DERIVATIVE_MAX = 256
_DENSE_FACTOR_MAX = 2048
_FACTOR_BLOCK = 512


def _as_columns(x):
    x = np.asarray(x)
    if x.ndim == 0:
        raise ValueError("Expected coefficients along axis zero")
    dtype = np.result_type(x, float)
    return x.astype(dtype, copy=False).reshape(len(x), -1), dtype


def _triangular_product(matrix, x, lower, transpose):
    """Dense triangular product: GEMV for one column, TRMM for blocks."""
    if x.shape[1] == 1:
        return (matrix.T if transpose else matrix) @ x
    return blas.dtrmm(1.0, matrix, x, lower=lower, trans_a=transpose)


def _real_apply(apply, x):
    """Apply a real linear map to real or complex columns."""
    if not np.iscomplexobj(x):
        return apply(x)
    c = x.shape[1]
    y = apply(np.concatenate((x.real, x.imag), axis=1))
    return y[:, :c] + 1j * y[:, c:]


@lru_cache(maxsize=32)
def _derivative_operator(n, k, s):
    """Upper-bidiagonal band of C.13.8 and, for small n, the dense D_v.

    For m < n-1, y_m / r_m + y_{m+1} = x_{m+1}/s with r_m = sqrt((m+1)/(k+m))
    and y_{n-1} = 0. The transpose solves the transposed (lower) system.
    """
    band = np.ones((2, n - 1))
    band[1] = recurrences.adjacent_ratios(k, n - 1, reciprocal=True)
    dense = None
    if n <= _DENSE_DERIVATIVE_MAX:
        dense = np.asfortranarray(_banded_derivative(band, s, np.eye(n), False))
        dense.setflags(write=False)
    return band, dense


def _banded_derivative(band, s, x, transpose):
    y = np.zeros_like(x)
    if len(x) == 1:
        return y
    if transpose:
        rhs, out = x[:-1], y[1:]
    else:
        rhs, out = x[1:], y[:-1]
    solution, info = lapack.dtbtrs(band, rhs / s, uplo="U", trans="TN"[not transpose])
    if info:
        raise ArithmeticError("Variance derivative band solve failed")
    out[:] = solution
    return y


def variance_derivative(x, k, s, transpose=False):
    """Apply ordinary variance differentiation along axis zero (C.13.8)."""
    x = np.asarray(x)
    shape = x.shape
    x, _ = _as_columns(x)
    band, dense = _derivative_operator(len(x), float(k), float(s))
    if dense is not None:
        y = _real_apply(lambda z: _triangular_product(dense, z, 0, transpose), x)
    else:
        y = _real_apply(lambda z: _banded_derivative(band, s, z, transpose), x)
    return y.reshape(shape)


class _SqrtFactor:
    """Triangular C.13.4 factor diag(e^row) T diag(e^-col) for delta = 1/2.

    T is the lower-triangular Toeplitz matrix of binomial(1/2, m). Small
    cutoffs keep the dense factor. Larger cutoffs split T recursively in
    halves: diagonal blocks stay dense and each off-diagonal Toeplitz block is
    applied by FFT after rescaling by a block-local exponent offset.
    """

    def __init__(self, n, k, s):
        self.n = n
        self.binomial = _binomial(0.5, n)
        self.row = (
            0.25 * np.log(s) + 0.5 * (gammaln(k + 0.5) - gammaln(k)) + _log_q(k, n)
        )
        self.col = _log_q(k + 0.5, n)
        self.blocks = {}
        self.dense = self._block(0, n) if n <= _DENSE_FACTOR_MAX else None

    def _block(self, lo, hi):
        rows, cols = np.tril_indices(hi - lo)
        a = self.binomial[rows - cols]
        block = np.zeros((hi - lo, hi - lo), order="F")
        block[rows, cols] = a * np.exp(self.row[lo + rows] - self.col[lo + cols])
        block.setflags(write=False)
        return block

    def _diagonal(self, lo, hi):
        block = self.blocks.get(lo)
        if block is None:
            block = self.blocks[lo] = self._block(lo, hi)
        return block

    def _apply(self, lo, hi, x, transpose):
        if hi - lo <= _FACTOR_BLOCK:
            return _triangular_product(self._diagonal(lo, hi), x, 1, transpose)
        mid = (lo + hi) // 2
        h = mid - lo
        y = np.empty_like(x)
        y[:h] = self._apply(lo, mid, x[:h], transpose)
        y[h:] = self._apply(mid, hi, x[h:], transpose)
        # Lower-left block: rows [mid, hi), columns [lo, mid).
        column = self.binomial[h : hi - lo]
        row = self.binomial[h:0:-1]
        col_log = -self.col[lo:mid]
        offset = np.max(col_log)
        col_scale = np.exp(col_log - offset)[:, None]
        row_scale = np.exp(self.row[mid:hi] + offset)[:, None]
        if transpose:
            y[:h] += col_scale * matmul_toeplitz((row, column), row_scale * x[h:])
        else:
            y[h:] += row_scale * matmul_toeplitz((column, row), col_scale * x[:h])
        return y

    def apply(self, x, transpose):
        if self.dense is not None:
            return _triangular_product(self.dense, x, 1, transpose)
        return self._apply(0, self.n, x, transpose)


@lru_cache(maxsize=8)
def _sqrt_factor(n, k, s):
    return _SqrtFactor(n, k, s)


def sqrt_factor_action(x, k, s, transpose=False):
    """Apply the triangular C.13.4 factor using only its scaled Toeplitz diagonals.

    Returns an (n, columns) array.
    """
    x, _ = _as_columns(x)
    factor = _sqrt_factor(len(x), float(k), float(s))
    y = _real_apply(lambda z: factor.apply(z, transpose), x)
    if not np.isfinite(y).all() and np.isfinite(x).all():
        raise ArithmeticError("Variance factor exceeds finite arithmetic range")
    return y
