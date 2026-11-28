"""Signed gamma Laguerre basis and exact polynomial projections."""

from dataclasses import dataclass
from functools import cached_property
from operator import index

import numpy as np
from scipy.special import gammaln

from .variance_connection import connection_factor, multiplication_family
from .variance_multiplication import (
    _DENSE_FACTOR_MAX,
    _as_columns,
    _factor_data,
    _real_apply,
    sqrt_factor_action,
    unit_gram,
    variance_derivative,
)


def variance_cutoffs(n):
    """Resolve a common cutoff or a pair ordered by variance factor."""
    modes = (n, n) if np.ndim(n) == 0 else tuple(n)
    if len(modes) != 2 or any(isinstance(k, (bool, np.bool_)) for k in modes):
        raise ValueError("Expected a positive integer cutoff or a pair of cutoffs")
    try:
        shape = tuple(index(k) for k in modes)
    except TypeError as exc:
        raise ValueError("Variance cutoffs must be integers") from exc
    if min(shape) < 1:
        raise ValueError("Variance cutoffs must be positive")
    return shape


def cutoff_setting(shape):
    """Represent equal resolutions by their historical scalar setting."""
    n1, n2 = shape
    return n1 if n1 == n2 else (n1, n2)


@dataclass
class Basis:
    k: float
    s: float
    n: int

    def __post_init__(self):
        if self.k <= 0 or self.s <= 0 or self.n < 1:
            raise ValueError("Invalid basis")

    @cached_property
    def _off_diagonal(self):
        i = np.arange(1, self.n)
        return np.sqrt(i * (self.k + (i - 1)))

    @cached_property
    def J(self):
        upper = np.diag(self._off_diagonal, 1)
        return np.diag(2 * np.arange(self.n) + self.k) + upper + upper.T

    @cached_property
    def T(self):
        return np.diag(np.arange(self.n, dtype=float)) + np.diag(self._off_diagonal, 1)

    @cached_property
    def D(self):
        return self.differentiate(np.eye(self.n))

    @cached_property
    def R(self):
        return self.multiply(0.5, 0.0)

    @cached_property
    def P(self):
        return self.differentiate(self.R.T, transpose=True).T

    def differentiate(self, x, transpose=False):
        """Apply the linear-time variance derivative to vector or block coefficients."""
        if np.ndim(x) == 0 or np.shape(x)[0] != self.n:
            raise ValueError("Expected coefficients on this variance basis")
        return variance_derivative(x, self.k, self.s, transpose)

    def _leverage_factored(self, x, transpose):
        y = x if transpose else self.differentiate(x)
        y = sqrt_factor_action(y, self.k, self.s, transpose=True)
        y = sqrt_factor_action(y, self.k, self.s).reshape(x.shape)
        return self.differentiate(y, transpose=True) if transpose else y

    @cached_property
    def _leverage_matrix(self):
        # Below the measured crossover one cached BLAS product beats the
        # three factored passes; above it only the factored form is kept.
        if self.n > _DENSE_FACTOR_MAX:
            return None
        matrix = self._leverage_factored(np.eye(self.n), False)
        matrix.setflags(write=False)
        return matrix

    def leverage_action(self, x, transpose=False):
        """Apply R D or its transpose without forming P (C.13.4, C.13.8)."""
        x = np.asarray(x)
        if x.ndim == 0 or x.shape[0] != self.n:
            raise ValueError("Expected coefficients on this variance basis")
        matrix = self._leverage_matrix
        if matrix is None:
            return self._leverage_factored(x, transpose)
        op = matrix.T if transpose else matrix
        columns, _ = _as_columns(x)
        return _real_apply(lambda z: op @ z, columns).reshape(x.shape)

    def boundary_columns(self):
        """Boundary coupling and first omitted columns of R and D (C.13.9)."""
        n = self.n
        edge = np.zeros(n + 1)
        edge[-1] = 1
        r = sqrt_factor_action(edge, self.k, self.s, transpose=True)
        r = sqrt_factor_action(r, self.k, self.s).ravel()[:n]
        d = variance_derivative(edge, self.k, self.s)[:n]
        return self.s * np.sqrt(n * (self.k + (n - 1))), r, d

    def displacement_factors(self, operator):
        """Return L, H for the finite boundary defect L @ H.T in C.13.9.

        The defects for R, D and P are [V,R], [V,D]+I and [V,P]+R,
        respectively. Each factor has at most two columns.
        """
        coupling, r, d = self.boundary_columns()
        edge = np.zeros(self.n)
        edge[-1] = 1
        if operator == "D":
            return (coupling * d)[:, None], edge[:, None]
        if operator == "P":
            d = sqrt_factor_action(d, self.k, self.s, transpose=True)
            left = sqrt_factor_action(d, self.k, self.s).ravel()
            right = self.differentiate(r, transpose=True)
        elif operator == "R":
            left = right = r
        else:
            raise ValueError("Expected variance operator R, D or P")
        return coupling * np.column_stack((left, -edge)), np.column_stack((edge, right))

    def values(self, v):
        x = np.asarray(v) / self.s
        a = np.empty((self.n,) + x.shape, dtype=np.result_type(x, float))
        a[0] = 1
        if self.n > 1:
            a[1] = (x - self.k) / np.sqrt(self.k)
        for j in range(1, self.n - 1):
            a[j + 1] = (
                (x - 2 * j - self.k) * a[j] - np.sqrt(j * (self.k + (j - 1))) * a[j - 1]
            ) / np.sqrt((j + 1) * (j + self.k))
        return a

    def multiplication_factor(self, delta, t=0.0):
        """Lower factor L of the finite projection of V**delta exp(-t V)."""
        if np.ndim(t) or t != 0:
            return connection_factor(self.n, self.k, self.s, delta, t, 0)[0]
        return (
            self.s ** (delta / 2)
            * _factor_data(self.n, self.k, delta, self.s * t, 0)[0]
        )

    def multiply(self, delta, t):
        if np.ndim(t) == 0 and t == 0:
            return self.s**delta * unit_gram(self.n, self.k, delta, 0, 0)[0]
        return self.multiplication_family((delta,), t)[0].value

    def multiplication_family(self, deltas, t, order=0, tilt_order=0):
        """Project powers at shared Laplace nodes. Include derivatives through order 2."""
        return multiplication_family(
            self.n, self.k, self.s, deltas, t, order, tilt_order
        )

    def multiplication_jet(self, delta=0.5, t=0.0):
        """All ordinary first and second partials in physical shape, scale and tilt."""
        return self.multiplication_family((delta,), t, order=2, tilt_order=2)[0]

    def multiplication_derivatives(self, delta=0.5, t=0.0):
        """Value and k, s, kk, ks, ss derivatives at fixed physical tilt."""
        if np.ndim(t) == 0 and t == 0:
            # At zero tilt the normalized recurrence specializes to a binomial
            # and an overall scale power. Reuse its shape partials across scales.
            B, Bk, Bkk = (
                self.s**delta * a for a in unit_gram(self.n, self.k, delta, 0, 2)
            )
            return (
                B,
                Bk,
                delta / self.s * B,
                Bkk,
                delta / self.s * Bk,
                delta * (delta - 1) / self.s**2 * B,
            )
        jet = self.multiplication_family((delta,), t, 2)[0]
        return jet.value, jet.k, jet.s, jet.kk, jet.ks, jet.ss

    def project(self, d, delta=0):
        den = 1 - self.s * d
        if np.real(den) <= 0 or self.k + delta <= 0:
            raise ValueError("Reference projection not integrable")
        rho = self.s * d / den
        a = np.zeros(self.n, complex)
        a[0] = 1
        last = 0j
        for j in range(self.n - 1):
            val = (
                (delta + (self.k + delta) * rho - j * (1 - rho)) * a[j]
                + rho * (self.k + j - 1) * last
            ) / (j + 1)
            last = a[j]
            a[j + 1] = val
        j = np.arange(self.n)
        return a * np.exp(
            delta * np.log(self.s)
            + gammaln(self.k + delta)
            - gammaln(self.k)
            - (self.k + delta) * np.log(complex(den))
            + 0.5 * (gammaln(j + 1) + gammaln(self.k) - gammaln(self.k + j))
        )
