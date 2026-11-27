"""Signed gamma Laguerre basis and exact polynomial projections."""

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, roots_genlaguerre


@dataclass
class Basis:
    k: float
    s: float
    n: int

    def __post_init__(self):
        if self.k <= 0 or self.s <= 0 or self.n < 1:
            raise ValueError("Invalid basis")
        n = self.n
        j = np.arange(n)
        off = np.sqrt(j[1:] * (j[1:] + self.k - 1))
        self.J = np.diag(2 * j + self.k) + np.diag(off, 1) + np.diag(off, -1)
        self.T = np.diag(j.astype(float)) + np.diag(off, 1)
        normlog = 0.5 * (gammaln(j + 1) + gammaln(self.k) - gammaln(self.k + j))
        m, l = np.triu_indices(n, 1)
        self.D = np.zeros((n, n))
        self.D[m, l] = (-1.0) ** (m + l + 1) * np.exp(normlog[l] - normlog[m]) / self.s
        self.R = self.multiply(0.5, 0)
        self.P = self.R @ self.D

    def values(self, v):
        x = np.asarray(v) / self.s
        a = np.empty((self.n,) + x.shape, dtype=np.result_type(x, float))
        a[0] = 1
        if self.n > 1:
            a[1] = (x - self.k) / np.sqrt(self.k)
        for j in range(1, self.n - 1):
            a[j + 1] = (
                (x - 2 * j - self.k) * a[j] - np.sqrt(j * (j + self.k - 1)) * a[j - 1]
            ) / np.sqrt((j + 1) * (j + self.k))
        return a

    def multiply(self, delta, t):
        # real t with 1+s*t>0; exact polynomial quadrature
        scale = 1 + self.s * t
        if scale <= 0 or self.k + delta <= 0:
            raise ValueError("Multiplication projection not integrable")
        x, w = roots_genlaguerre(self.n, self.k + delta - 1)
        L = self.values(self.s * x / scale)
        return (
            (L * w)
            @ L.T
            * np.exp(
                delta * np.log(self.s)
                - gammaln(self.k)
                - (self.k + delta) * np.log(scale)
            )
        )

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
