"""C.7 canonical weighted coefficients."""

from dataclasses import dataclass

import numpy as np

from .parameters import Parameters


@dataclass(frozen=True)
class Arguments:
    z: complex = 0
    p: tuple = (0, 0)
    omega: complex = 0
    gamma: tuple = (0, 0, 0)
    xi: complex = 0

    def __post_init__(self):
        if len(self.p) != 2 or len(self.gamma) != 3:
            raise ValueError("Invalid transform argument dimensions")
        if not np.isfinite([self.z, *self.p, self.omega, *self.gamma, self.xi]).all():
            raise ValueError("Nonfinite transform argument")
        object.__setattr__(self, "p", tuple(self.p))
        object.__setattr__(self, "gamma", tuple(self.gamma))

    def real(self):
        return Arguments(
            np.real(self.z),
            tuple(np.real(self.p)),
            np.real(self.omega),
            tuple(np.real(self.gamma)),
            np.real(self.xi),
        )


@dataclass(frozen=True)
class Coefficients:
    b: np.ndarray
    c: np.ndarray
    cross: complex
    j: complex
    ell12: complex
    ell21: complex
    d12: float
    density_weight: complex


def coefficients(P: Parameters, A: Arguments):
    z, w, g, xi = A.z, A.omega, A.gamma, A.xi
    ww = w * (w - 1)
    sig = P.arr("sigma")
    kp = P.arr("kappa_p")
    kq = P.arr("kappa_q")
    eta = P.arr("eta")
    # Do not form density matrices at the P/Q endpoints.
    N = P.density_matrices[2] if ww != 0 else np.zeros((2, 2))
    b = eta * z - kp - w * (kq - kp)
    c = 0.5 * z * (z - 1) + 0.5 * ww * np.diag(N) + np.array(g[:2])
    cross = P.a * z * (z - w) + ww * N[0, 1] + g[2]
    sj = P.sigma_j**2
    AJ = 1 - 2 * sj * xi
    if np.real(AJ) <= 0:
        raise ValueError("Gaussian jump-square moment diverges")
    BJ = z + w * P.mu_j_q / sj
    logJ = (
        (1 - w) * np.log(P.lambda_p)
        + w * np.log(P.lambda_q)
        - 0.5 * np.log(complex(AJ))
        + sj * BJ**2 / (2 * AJ)
        - w * P.mu_j_q**2 / (2 * sj)
    )
    # Exact endpoint scalar forms avoid cancellation of drift and irrelevant parameters.
    if w in (0, 1) and xi == 0:
        j = (
            (P.m * z + P.lambda_p * np.expm1(sj * z * z / 2))
            if w == 0
            else (
                (P.r - P.q - P.chi_q) * z
                + P.lambda_q * np.expm1(P.mu_j_q * z + sj * z * z / 2)
            )
        )
    else:
        j = (
            (P.m - w * P.premium) * z
            + np.exp(logJ)
            - (1 - w) * P.lambda_p
            - w * P.lambda_q
        )
    return Coefficients(
        b,
        c,
        cross,
        complex(j),
        P.c12 * sig[1] * z,
        P.c21 * sig[0] * z,
        P.b * sig.prod(),
        ww / 2,
    )
