"""C.6 structural model and density loading."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass(frozen=True)
class Factor:
    kappa_p: float
    theta_p: float
    sigma: float
    rho: float
    kappa_q: float

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.kappa_p, self.theta_p, self.sigma, self.rho, self.kappa_q]
            ).all()
            or min(self.kappa_p, self.theta_p, self.sigma, self.kappa_q) <= 0
            or abs(self.rho) >= 1
        ):
            raise ValueError("Invalid CIR factor")

    @classmethod
    def natural(cls, kappa_p, k, s, rho, kappa_q):
        return cls(kappa_p, k * s, np.sqrt(2 * kappa_p * s), rho, kappa_q)

    @property
    def alpha(self):
        return self.sigma**2 / 2

    @property
    def beta(self):
        return self.kappa_p * self.theta_p

    @property
    def k(self):
        return self.beta / self.alpha

    @property
    def s(self):
        return self.alpha / self.kappa_p

    @property
    def theta_q(self):
        return self.beta / self.kappa_q

    @property
    def eta(self):
        return self.rho * self.sigma


@dataclass(frozen=True)
class Parameters:
    factor1: Factor
    factor2: Factor
    a: float
    b: float
    c12: float
    c21: float
    lambda_p: float
    lambda_q: float
    sigma_j: float
    mu_j_q: float
    m: float
    r: float = 0.04
    q: float = 0.01
    restricted_mode: bool = False

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.a,
                    self.b,
                    self.c12,
                    self.c21,
                    self.lambda_p,
                    self.lambda_q,
                    self.sigma_j,
                    self.mu_j_q,
                    self.m,
                    self.r,
                    self.q,
                ]
            ).all()
            or min(self.lambda_p, self.lambda_q, self.sigma_j) <= 0
        ):
            raise ValueError("Invalid scalar parameters")
        if np.linalg.eigvalsh(self.C)[0] <= 0:
            raise ValueError("Correlation matrix must be positive definite")
        if self.restricted_mode:
            x = (self.r - self.q - self.m) / self.lambda_q
            if x <= -1:
                raise ValueError("Restricted jump mean does not exist")
            object.__setattr__(self, "mu_j_q", float(np.log1p(x) - self.sigma_j**2 / 2))

    @property
    def factors(self):
        return self.factor1, self.factor2

    def arr(self, key):
        return np.array([getattr(f, key) for f in self.factors])

    @cached_property
    def C(self):
        r1, r2 = self.arr("rho")
        a, b, c, d = self.a, self.b, self.c12, self.c21
        A = np.array(
            [[1, r1, a, c], [r1, 1, d, b], [a, d, 1, r2], [c, b, r2, 1]], float
        )
        A.setflags(write=False)
        return A

    @property
    def chi_q(self):
        return self.lambda_q * np.expm1(self.mu_j_q + self.sigma_j**2 / 2)

    @property
    def chi_p(self):
        return self.lambda_p * np.expm1(self.sigma_j**2 / 2)

    @property
    def premium(self):
        return 0.0 if self.restricted_mode else self.m + self.chi_q - self.r + self.q

    @cached_property
    def density_matrices(self):
        l = (self.arr("kappa_q") - self.arr("kappa_p")) / self.arr("sigma")
        L = np.array([[0, self.a / 2], [l[0], 0], [self.a / 2, 0], [0, l[1]]])
        E = np.array([[1, 0], [0, 0], [0, 1], [0, 0]])
        fac = cho_factor(self.C)
        WL = cho_solve(fac, L)
        WE = cho_solve(fac, E)
        N = L.T @ WL
        M = L.T @ WE
        H = E.T @ WE
        out = (L, E, (N + N.T) / 2, (M + M.T) / 2, (H + H.T) / 2)
        for x in out:
            x.setflags(write=False)
        return out

    def loading(self, v):
        v = state(v)
        u = np.sqrt(v)
        L, E, *_ = self.density_matrices
        if self.premium == 0:
            return L @ u
        if v.sum() == 0:
            raise ValueError("Singular density loading at joint origin")
        return L @ u + self.premium / v.sum() * (E @ u)

    def residual(self, v):
        v = state(v)
        u = np.sqrt(v)
        R = v.sum()
        _, _, _, M, H = self.density_matrices
        if self.premium == 0:
            return 0.0
        if R == 0:
            raise ValueError("Singular density potential")
        return 2 * self.premium * (u @ M @ u) / R + self.premium**2 * (u @ H @ u) / R**2

    def restricted(self):
        x = (self.r - self.q - self.m) / self.lambda_q
        if x <= -1:
            raise ValueError("Restricted jump mean does not exist")
        return replace(self, restricted_mode=True)


def state(v):
    v = np.asarray(v, float)
    if v.shape != (2,) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Expected two finite nonnegative variances")
    return v


def benchmark():
    return Parameters(
        Factor.natural(3, 1.4, 0.02, -0.55, 4),
        Factor.natural(12, 0.9, 0.02, -0.45, 15),
        0.15,
        0.10,
        -0.05,
        0.08,
        0.5,
        0.8,
        0.12,
        -0.05,
        0.08,
    )
