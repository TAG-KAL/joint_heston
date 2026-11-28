"""Natural-coordinate tangent of the entire canonical finite generator.
Includes differentiated outer Gauss-Jacobi density quadrature and inner Gram factors and restricted chart.
"""

import numpy as np

from ..model import Coefficients, coefficients
from ..spectral import Tensor
from ..spectral.density import density_batches
from .quadrature import jacobi_rule, multiply_direction_family
from .structural import basis_direction


def canonical_direction(P, A, d):
    d = np.asarray(d, float)
    kp = P.arr("kappa_p")
    kq = P.arr("kappa_q")
    s = P.arr("s")
    sig = P.arr("sigma")
    rho = P.arr("rho")
    dkp, dk, ds, drho, dkq = d[:10].reshape(2, 5).T
    da, db, dc12, dc21, dlp, dlq, dsj, dmu, dm = d[10:]
    dsig = sig / 2 * (dkp / kp + ds / s)
    deta = drho * sig + rho * dsig
    sj = P.sigma_j**2
    dsj2 = 2 * P.sigma_j * dsj
    if P.restricted_mode:
        if dmu != 0:
            raise ValueError("Restricted jump mean is derived")
        dmu = (-dm - (P.r - P.q - P.m) * dlq / P.lambda_q) / (
            P.lambda_q + P.r - P.q - P.m
        ) - dsj2 / 2
    expj = np.exp(P.mu_j_q + sj / 2)
    dpi = dm + dlq * (expj - 1) + P.lambda_q * expj * (dmu + dsj2 / 2)
    if P.restricted_mode:
        dpi = 0.0
    dC = np.array(
        [
            [0, drho[0], da, dc12],
            [drho[0], 0, dc21, db],
            [da, dc21, 0, drho[1]],
            [dc12, db, drho[1], 0],
        ]
    )
    L, E, _N, _M, _H = P.density_matrices
    dlam = (dkq - dkp) / sig - (kq - kp) * dsig / sig**2
    dL = np.array([[0, da / 2], [dlam[0], 0], [da / 2, 0], [0, dlam[1]]])
    WL = np.linalg.solve(P.C, L)
    WE = np.linalg.solve(P.C, E)
    dN = dL.T @ WL + WL.T @ dL - WL.T @ dC @ WL
    dM = dL.T @ WE - WL.T @ dC @ WE
    dM = (dM + dM.T) / 2
    dH = -WE.T @ dC @ WE
    z, w, xi = A.z, A.omega, A.xi
    ww = w * (w - 1)
    mu = P.mu_j_q
    AJ = 1 - 2 * sj * xi
    dAJ = -2 * dsj2 * xi
    BJ = z + w * mu / sj
    dBJ = w * (dmu / sj - mu * dsj2 / sj**2)
    logJ = (
        (1 - w) * np.log(P.lambda_p)
        + w * np.log(P.lambda_q)
        - 0.5 * np.log(complex(AJ))
        + sj * BJ**2 / (2 * AJ)
        - w * mu**2 / (2 * sj)
    )
    dlog = (
        (1 - w) * dlp / P.lambda_p
        + w * dlq / P.lambda_q
        - 0.5 * dAJ / AJ
        + dsj2 * BJ**2 / (2 * AJ)
        + sj * BJ * dBJ / AJ
        - sj * BJ**2 * dAJ / (2 * AJ**2)
        - w * mu * dmu / sj
        + w * mu**2 * dsj2 / (2 * sj**2)
    )
    dj = (dm - w * dpi) * z + np.exp(logJ) * dlog - (1 - w) * dlp - w * dlq
    dc = Coefficients(
        deta * z - (1 - w) * dkp - w * dkq,
        0.5 * ww * np.diag(dN),
        da * z * (z - w) + ww * dN[0, 1],
        dj,
        z * (dc12 * sig[1] + P.c12 * dsig[1]),
        z * (dc21 * sig[0] + P.c21 * dsig[0]),
        db * sig.prod() + P.b * (dsig[0] * sig[1] + sig[0] * dsig[1]),
        0.0,
    )
    return dc, dk, ds, dkp, dpi, dM, dH


def density_direction(E, dk, ds, dpi, dM, dH):
    P = E.params
    a, b = E.bases
    ks = a.k + b.k
    dks = sum(dk)
    if ks <= 1:
        raise ValueError("Density derivative requires k1+k2>1")
    x, w, dx, dw = jacobi_rule(E.density_nodes, ks, dks)
    scale = 1 / np.sqrt(a.s * b.s)
    dscale = -0.5 * scale * (ds[0] / a.s + ds[1] / b.s)
    pi = P.premium
    _, _, _, M, H = P.density_matrices
    out = []
    ts = scale * x / (1 - x)
    dts = dscale * x / (1 - x) + scale * dx / (1 - x) ** 2
    fac = scale / (1 - x) ** ks
    weights = w * fac
    dweights = dw * fac + weights * (
        dscale / scale - dks * np.log(1 - x) + ks * dx / (1 - x)
    )
    for block in density_batches(len(x), E.bases, fields=3):
        U, V = [
            multiply_direction_family(bas, (0, 0.5, 1), ts[block], k, s, dts[block])
            for bas, k, s in zip(E.bases, dk, ds)
        ]
        for row, idx in enumerate(range(block.start, block.stop)):
            t, dt = ts[idx], dts[idx]
            C = 2 * pi * M + pi * pi * t * H
            dC = (
                2 * dpi * M
                + 2 * pi * dM
                + (2 * pi * dpi * t + pi * pi * dt) * H
                + pi * pi * t * dH
            )
            A = weights[idx] * C
            dA = dweights[idx] * C + weights[idx] * dC
            for i, j, k, l, f in ((0, 0, 2, 0, 1), (1, 1, 0, 2, 1), (0, 1, 1, 1, 2)):
                X, dX = (v[row] for v in U[k])
                Y, dY = (v[row] for v in V[l])
                out.extend(
                    [(f * dA[i, j], X, Y), (f * A[i, j], dX, Y), (f * A[i, j], X, dY)]
                )
    return out


def generator_direction(E, A, d):
    P = E.params
    c = coefficients(P, A)
    dc, dk, ds, dkp, dpi, dM, dH = canonical_direction(P, A, d)
    a, b = E.bases
    I, J = np.eye(a.n), np.eye(b.n)
    dsingle = []
    R = []
    D = []
    for i, x in enumerate(E.bases):
        j, t, _, r, p = basis_direction(x, dk[i], ds[i])
        R.append(r)
        D.append(p)
        kp = P.arr("kappa_p")[i]
        dsingle.append(
            np.diag(-np.arange(x.n) * dkp[i])
            + (dc.b[i] + dkp[i]) * x.T
            + (c.b[i] + kp) * t
            + dc.c[i] * x.s * x.J
            + c.c[i] * (ds[i] * x.J + x.s * j)
        )
    base = [(1, dsingle[0], J), (1, I, dsingle[1]), (dc.j, I, J)]
    terms = base.copy()
    for q, dq, U, dU, V, dV in (
        (c.cross, dc.cross, a.R, R[0], b.R, R[1]),
        (c.ell12, dc.ell12, a.R, R[0], b.P, D[1]),
        (c.ell21, dc.ell21, a.P, D[0], b.R, R[1]),
        (c.d12, dc.d12, a.P, D[0], b.P, D[1]),
    ):
        terms.extend([(dq, U, V), (q, dU, V), (q, U, dV)])
    if c.density_weight != 0 and (P.premium != 0 or dpi != 0):
        terms.extend(
            (c.density_weight * q, U, V)
            for q, U, V in density_direction(E, dk, ds, dpi, dM, dH)
        )
    return Tensor((a.n, b.n), terms), dk, ds, dc, Tensor((a.n, b.n), base)
