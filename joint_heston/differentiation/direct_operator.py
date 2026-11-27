"""Analytic direct real-space endpoint generator and bounded source derivatives.
Natural coordinates; log basis, quadrature rules, r and q are held fixed.
"""

from dataclasses import dataclass

import numpy as np

from ..direct import Tensor3
from .structural import basis_direction


@dataclass(frozen=True)
class RealDirection:
    G: object
    drift: float
    lam: float
    mu: float
    sigma_j: float
    variance: np.ndarray
    dk: np.ndarray
    ds: np.ndarray


def real_direction(generator, direction):
    P = generator.engine.params
    d = np.asarray(direction, float)
    if generator.return_weight != 1:
        raise NotImplementedError(
            "Weighted return generator tangent not yet integrated"
        )
    if d.shape != (19,):
        raise ValueError("Expected 19 natural coordinates")
    parts = d[:10].reshape(2, 5)
    dkp, dk, ds, drho, dkq = parts.T
    da, db, dc12, dc21, dlp, dlq, dsj, dmu, dm = d[10:]
    if P.restricted_mode:
        if dmu != 0:
            raise ValueError("Restricted mean is derived")
        dmu = (-dm - (P.r - P.q - P.m) * dlq / P.lambda_q) / (
            P.lambda_q + P.r - P.q - P.m
        ) - P.sigma_j * dsj
    sig = P.arr("sigma")
    kp = P.arr("kappa_p")
    kq = P.arr("kappa_q")
    s = P.arr("s")
    dsig = sig / 2 * (dkp / kp + ds / s)
    eta = P.arr("eta")
    deta = drho * sig + P.arr("rho") * dsig
    q = generator.measure == "Q"
    stock = int(generator.stock)
    a, b = generator.engine.bases
    log = generator.log
    I, J, K = np.eye(a.n), np.eye(b.n), np.eye(log.dim)
    D, H = log.D1, log.D2
    aJ, aT, _, aR, aP = basis_direction(a, dk[0], ds[0])
    bJ, bT, _, bR, bP = basis_direction(b, dk[1], ds[1])
    dva = ds[0] * a.J + a.s * aJ
    dvb = ds[1] * b.J + b.s * bJ
    sigprod = sig.prod()
    dsigprod = dsig[0] * sig[1] + sig[0] * dsig[1]
    d12 = P.b * sigprod
    dd12 = db * sigprod + P.b * dsigprod
    drift_d = dm
    if q:
        expj = np.exp(P.mu_j_q + P.sigma_j**2 / 2)
        drift_d = -(dlq * (expj - 1) + P.lambda_q * expj * (dmu + P.sigma_j * dsj))
    mu_d = dmu if q else 0.0
    lam_d = dlq if q else dlp
    if stock:
        lam_d = expj * dlq + generator.lam * (dmu + P.sigma_j * dsj)
        mu_d = dmu + 2 * P.sigma_j * dsj
    Gd = []
    for i, Td in enumerate((aT, bT)):
        x = (a, b)[i]
        Gd.append(
            np.diag(-np.arange(x.n) * dkp[i])
            + ((dkp[i] - dkq[i]) * x.T + (kp[i] - kq[i]) * Td if q else 0)
        )
    terms = [
        (1, (Gd[0], J, K)),
        (1, (I, Gd[1], K)),
        (dd12, (a.P, b.P, K)),
        (d12, (aP, b.P, K)),
        (d12, (a.P, bP, K)),
        (drift_d, (I, J, D)),
        (
            lam_d,
            (
                I,
                J,
                log.gaussian_jump(generator.mu, P.sigma_j, generator.jump_nodes) - K,
            ),
        ),
        (
            generator.lam,
            (
                I,
                J,
                log.gaussian_jump_direction(
                    generator.mu, P.sigma_j, mu_d, dsj, generator.jump_nodes
                ),
            ),
        ),
    ]
    Hdiag = H + (-1 + 2 * stock) * D if q else H - D
    Hcross = Hdiag if q else H
    terms += [
        (0.5, (dva, J, Hdiag)),
        (0.5, (I, dvb, Hdiag)),
        (da, (a.R, b.R, Hcross)),
        (P.a, (aR, b.R, Hcross)),
        (P.a, (a.R, bR, Hcross)),
    ]
    W = D + stock * K
    terms += [
        (deta[0], (a.T, J, W)),
        (eta[0], (aT, J, W)),
        (deta[1], (I, b.T, W)),
        (eta[1], (I, bT, W)),
        ((dc21 * sig[0] + P.c21 * dsig[0]), (a.P, b.R, W)),
        (P.c21 * sig[0], (aP, b.R, W)),
        (P.c21 * sig[0], (a.P, bR, W)),
        ((dc12 * sig[1] + P.c12 * dsig[1]), (a.R, b.P, W)),
        (P.c12 * sig[1], (aR, b.P, W)),
        (P.c12 * sig[1], (a.R, bP, W)),
    ]
    var = (
        np.outer(dva[:, 0], J[:, 0])
        + np.outer(I[:, 0], dvb[:, 0])
        + 2 * da * np.outer(a.R[:, 0], b.R[:, 0])
        + 2 * P.a * (np.outer(aR[:, 0], b.R[:, 0]) + np.outer(a.R[:, 0], bR[:, 0]))
    )
    return RealDirection(
        Tensor3(generator.G.shape, terms),
        float(drift_d),
        float(lam_d),
        float(mu_d),
        float(dsj),
        var,
        dk,
        ds,
    )


def source_direction(s, left, right, d):
    from scipy.special import ndtr

    if left == right:
        return np.zeros(s.generator.G.shape)
    x, w, L = s.quadrature()
    a = s.width
    g = s.generator
    P = s.engine.params
    pdf = lambda y: np.exp(-0.5 * y * y) / np.sqrt(2 * np.pi)
    d1 = (right - left) * pdf(x / a) / a
    d2 = -x / a**2 * d1
    sigma = np.hypot(a, P.sigma_j)
    y = (x + g.mu) / sigma
    jump = (right - left) * (ndtr(y) - ndtr(x / a))
    jump_d = (
        (right - left) * pdf(y) * (d.mu / sigma - y * P.sigma_j * d.sigma_j / sigma**2)
    )
    cash = L @ (w * (d.drift * d1 + d.lam * jump + g.lam * jump_d))
    diff = L @ (w * (d2 + (-1 + 2 * g.stock) * d1))
    return g.one[:, :, None] * cash + 0.5 * d.variance[:, :, None] * diff
