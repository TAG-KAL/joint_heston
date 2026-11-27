"""Canonical transform argument derivatives."""

import numpy as np

from ..model import Coefficients
from ..spectral import Tensor


def argument_derivative(P, A, name, order=1):
    """First/second pure derivatives of canonical coefficients, including the density weight."""
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    z, w = A.z, A.omega
    N = P.density_matrices[2] if name == "omega" else np.zeros((2, 2))
    sig = P.arr("sigma")
    sj = P.sigma_j**2
    mu = P.mu_j_q
    AJ = 1 - 2 * sj * A.xi
    BJ = z + w * mu / sj
    J = np.exp(
        (1 - w) * np.log(P.lambda_p)
        + w * np.log(P.lambda_q)
        - 0.5 * np.log(complex(AJ))
        + sj * BJ**2 / (2 * AJ)
        - w * mu**2 / (2 * sj)
    )
    b = np.zeros(2, complex)
    c = b.copy()
    cross = j = l12 = l21 = dw = 0j
    if name == "z":
        f = sj * BJ / AJ
        ff = sj / AJ
        if order == 1:
            b = P.arr("eta")
            c[:] = z - 0.5
            cross = P.a * (2 * z - w)
            l12 = P.c12 * sig[1]
            l21 = P.c21 * sig[0]
            j = P.m - w * P.premium + J * f
        else:
            c[:] = 1
            cross = 2 * P.a
            j = J * (ff + f * f)
    elif name == "omega":
        f = np.log(P.lambda_q / P.lambda_p) + mu * BJ / AJ - mu**2 / (2 * sj)
        ff = mu**2 / (sj * AJ)
        if order == 1:
            b = P.arr("kappa_p") - P.arr("kappa_q")
            c = (w - 0.5) * np.diag(N)
            cross = -P.a * z + (2 * w - 1) * N[0, 1]
            dw = w - 0.5
            j = -P.premium * z + J * f + P.lambda_p - P.lambda_q
        else:
            c = np.diag(N)
            cross = 2 * N[0, 1]
            dw = 1
            j = J * (ff + f * f)
    elif name == "xi":
        f = sj / AJ + sj**2 * BJ**2 / AJ**2
        ff = 2 * sj**2 / AJ**2 + 4 * sj**3 * BJ**2 / AJ**3
        j = J * (f if order == 1 else f * f + ff)
    elif name in ("gamma1", "gamma2", "gamma_cross"):
        if order == 1:
            if name == "gamma_cross":
                cross = 1
            else:
                c[int(name[-1]) - 1] = 1
    else:
        raise ValueError("Unknown argument derivative")
    return Coefficients(b, c, cross, j, l12, l21, 0.0, dw)


def derivative_operator(engine, A, name, order=1):
    P = engine.params
    c = argument_derivative(P, A, name, order)
    a, b = engine.bases
    I, J = np.eye(a.n), np.eye(b.n)
    G = [c.b[i] * x.T + c.c[i] * x.s * x.J for i, x in enumerate(engine.bases)]
    terms = [
        (1, G[0], J),
        (1, I, G[1]),
        (c.j, I, J),
        (c.cross, a.R, b.R),
        (c.ell12, a.R, b.P),
        (c.ell21, a.P, b.R),
    ]
    if c.density_weight != 0 and P.premium != 0:
        terms.extend((c.density_weight * q, A, B) for q, A, B in engine.density)
    return Tensor((a.n, b.n), terms)
