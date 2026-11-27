"""C.10 endpoint structural gradients in natural coordinates, fixed finite cutoff.

The derivative includes the moving testing/trial basis and gamma reference. This
module deliberately does not claim analytic structural derivatives of the rational
intermediate-density operator, reduced POD training, or the continuum limit.
"""

from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import digamma, gammaln

from ..model import Factor, coefficients
from ..spectral import Tensor

NAMES = tuple(
    f"{key}{i}" for i in (1, 2) for key in ("kappa_p", "k", "s", "rho", "kappa_q")
) + ("a", "b", "c12", "c21", "lambda_p", "lambda_q", "sigma_j", "mu_j_q", "m")


def natural_vector(P):
    return np.array(
        [
            getattr(f, key)
            for f in P.factors
            for key in ("kappa_p", "k", "s", "rho", "kappa_q")
        ]
        + [getattr(P, key) for key in NAMES[10:]]
    )


def from_natural(P, x):
    x = np.asarray(x, float)
    if x.shape != (19,):
        raise ValueError("Expected 19 natural parameters")
    return replace(
        P,
        factor1=Factor.natural(*x[:5]),
        factor2=Factor.natural(*x[5:10]),
        **dict(zip(NAMES[10:], x[10:])),
    )


def shape_connection(basis, delta):
    """Connection coefficients to Laguerre order k+delta-1 and their shape derivative."""
    k = basis.k
    n = basis.n
    idx = np.arange(n)
    m, j = np.triu_indices(n)

    def logq(k):
        return 0.5 * (gammaln(idx + 1) + gammaln(k) - gammaln(k + idx))

    q0, q1 = logq(k), logq(k + delta)
    coeff = np.ones(n)
    for i in range(1, n):
        coeff[i] = coeff[i - 1] * (i - 1 - delta) / i
    C = np.zeros((n, n))
    C[m, j] = (-1.0) ** (j - m) * coeff[j - m] * np.exp(q0[j] - q1[m])
    d0 = -0.5 * (digamma(k + idx) - digamma(k))
    d1 = -0.5 * (digamma(k + delta + idx) - digamma(k + delta))
    Ck = C * (d0[None, :] - d1[:, None])
    return C, Ck


def basis_direction(b, dk, ds):
    n = b.n
    idx = np.arange(n)
    _m, _j = np.triu_indices(n, 1)
    Jk = np.eye(n)
    Tk = np.zeros((n, n))
    off = np.arange(1, n)
    d = off / (2 * np.sqrt(off * (off + b.k - 1)))
    Jk += np.diag(d, 1) + np.diag(d, -1)
    Tk += np.diag(d, 1)
    Dk = b.D * 0.5 * (digamma(b.k + idx)[:, None] - digamma(b.k + idx)[None, :])
    C, Ck = shape_connection(b, 0.5)
    pref = np.exp(0.5 * np.log(b.s) + gammaln(b.k + 0.5) - gammaln(b.k))
    Rk = pref * (Ck.T @ C + C.T @ Ck + (digamma(b.k + 0.5) - digamma(b.k)) * (C.T @ C))
    dD = dk * Dk - ds / b.s * b.D
    dR = dk * Rk + ds / (2 * b.s) * b.R
    return dk * Jk, dk * Tk, dD, dR, dR @ b.D + b.R @ dD


def basis_value_direction(b, v, dk, ds):
    L = b.values(v)
    n = b.n
    idx = np.arange(n)
    m, j = np.triu_indices(n, 1)
    q = 0.5 * (gammaln(idx + 1) + gammaln(b.k) - gammaln(b.k + idx))
    K = np.diag(-0.5 * (digamma(b.k + idx) - digamma(b.k)))
    K[m, j] = (-1.0) ** (j - m) * np.exp(q[j] - q[m]) / (j - m)
    return dk * (K.T @ L) - ds / b.s * (b.T.T @ L)


def projection_direction(b, p, dk, ds):
    den = 1 - b.s * p
    rho = b.s * p / den
    drho = p * ds / den**2
    n = b.n
    a = np.empty(n, complex)
    d = np.empty(n, complex)
    a[0] = np.exp(-b.k * np.log(complex(den)))
    d[0] = a[0] * (-dk * np.log(complex(den)) + b.k * p * ds / den)
    for i in range(n - 1):
        fac = np.sqrt((b.k + i) / (i + 1))
        f = fac * rho
        df = fac * drho + f * dk / (2 * (b.k + i))
        a[i + 1] = a[i] * f
        d[i + 1] = d[i] * f + a[i] * df
    return d


def endpoint_direction(engine, A, direction, return_coefficients=False):
    """Generator directional derivative for omega=0 or 1, all 19 natural coordinates."""
    if A.omega not in (0, 1):
        raise NotImplementedError(
            "Structural derivatives currently support P/Q endpoints only"
        )
    if engine.params.restricted_mode:
        raise NotImplementedError(
            "Structural tangents use the extended 19-coordinate parameterization"
        )
    d = np.asarray(direction, float)
    if d.shape != (19,):
        raise ValueError("Expected 19-vector")
    P = engine.params
    c = coefficients(P, A)
    z, w = A.z, A.omega
    parts = d[:10].reshape(2, 5)
    dkp, dk, ds, drho, dkq = parts.T
    da, db, dc12, dc21, dlp, dlq, dsj, dmu, dm = d[10:]
    sig = P.arr("sigma")
    kp = P.arr("kappa_p")
    ss = P.arr("s")
    rho = P.arr("rho")
    dsig = sig / 2 * (dkp / kp + ds / ss)
    deta = drho * sig + rho * dsig
    dcoefb = deta * z - (1 - w) * dkp - w * dkq
    dcross = da * z * (z - w)
    dl12 = z * (dc12 * sig[1] + P.c12 * dsig[1])
    dl21 = z * (dc21 * sig[0] + P.c21 * dsig[0])
    dd12 = db * sig.prod() + P.b * (dsig[0] * sig[1] + sig[0] * dsig[1])
    # General Gaussian jump-square loading, endpoint drift cancellation preserved.
    sj = P.sigma_j**2
    dsj2 = 2 * P.sigma_j * dsj
    mu = P.mu_j_q if w else 0.0
    dmean = dmu if w else 0.0
    lam = P.lambda_q if w else P.lambda_p
    dlam = dlq if w else dlp
    AJ = 1 - 2 * sj * A.xi
    dAJ = -2 * dsj2 * A.xi
    BJ = z + 2 * A.xi * mu
    # Gaussian expectation using mean shift: exp(z*mu+xi*mu^2+sj*(z+2xi*mu)^2/(2AJ))/sqrt(AJ)
    logJ = z * mu + A.xi * mu**2 + sj * BJ**2 / (2 * AJ) - 0.5 * np.log(complex(AJ))
    J = np.exp(logJ)
    dBJ = 2 * A.xi * dmean
    dlog = (
        (z + 2 * A.xi * mu) * dmean
        + dsj2 * BJ**2 / (2 * AJ)
        + sj * BJ * dBJ / AJ
        - sj * BJ**2 * dAJ / (2 * AJ**2)
        - 0.5 * dAJ / AJ
    )
    dchi = dlq * np.expm1(P.mu_j_q + sj / 2) + P.lambda_q * np.exp(
        P.mu_j_q + sj / 2
    ) * (dmu + dsj2 / 2)
    dj = (dm if w == 0 else -dchi) * z + dlam * (J - 1) + lam * J * dlog
    a, b = engine.bases
    I1, I2 = np.eye(a.n), np.eye(b.n)
    dG = []
    dR = []
    dP = []
    for i, x in enumerate(engine.bases):
        j1, t1, _, r1, p1 = basis_direction(x, dk[i], ds[i])
        dR.append(r1)
        dP.append(p1)
        dG.append(
            np.diag(-np.arange(x.n) * dkp[i])
            + (dcoefb[i] + dkp[i]) * x.T
            + (c.b[i] + kp[i]) * t1
            + c.c[i] * (ds[i] * x.J + x.s * j1)
        )
    terms = [(1, dG[0], I2), (1, I1, dG[1]), (dj, I1, I2)]
    for q, dq, A0, A1, B0, B1 in [
        (c.cross, dcross, a.R, dR[0], b.R, dR[1]),
        (c.ell12, dl12, a.R, dR[0], b.P, dP[1]),
        (c.ell21, dl21, a.P, dP[0], b.R, dR[1]),
        (c.d12, dd12, a.P, dP[0], b.P, dP[1]),
    ]:
        terms.extend([(dq, A0, B0), (q, A1, B0), (q, A0, B1)])
    if return_coefficients:
        from ..model import Coefficients

        return (
            Tensor((a.n, b.n), terms),
            dk,
            ds,
            Coefficients(dcoefb, np.zeros(2), dcross, dj, dl12, dl21, dd12, 0.0),
            Tensor((a.n, b.n), terms[:3]),
        )
    return Tensor((a.n, b.n), terms), dk, ds


def structural_tangent(engine, A, tau, v, direction):
    """Value and directional gradient of the full finite Galerkin conditional transform."""
    engine._check(A, tau, v)
    G = engine.operators(A)[1][0]
    dG, dk, ds = endpoint_direction(engine, A, direction)
    sh = G.shape
    n = int(np.prod(sh))
    a, b = engine.bases
    x1, x2 = a.project(A.p[0]), b.project(A.p[1])
    dx1 = projection_direction(a, A.p[0], dk[0], ds[0])
    dx2 = projection_direction(b, A.p[1], dk[1], ds[1])
    X = np.outer(x1, x2)
    dX = np.outer(dx1, x2) + np.outer(x1, dx2)

    def mv(x):
        u = x[:n].reshape(sh, order="F")
        du = x[n:].reshape(sh, order="F")
        return np.r_[
            G.action(u).ravel(order="F"), (dG.action(u) + G.action(du)).ravel(order="F")
        ]

    def rmv(x):
        u = x[:n].reshape(sh, order="F")
        du = x[n:].reshape(sh, order="F")
        return np.r_[
            (G.adjoint(u) + dG.adjoint(du)).ravel(order="F"),
            G.adjoint(du).ravel(order="F"),
        ]

    op = LinearOperator((2 * n, 2 * n), matvec=mv, rmatvec=rmv, dtype=np.complex128)
    y = expm_multiply(
        tau * op,
        np.r_[X.ravel(order="F"), dX.ravel(order="F")],
        traceA=2 * tau * G.trace,
    )
    Y = y[:n].reshape(sh, order="F")
    dY = y[n:].reshape(sh, order="F")
    l1, l2 = engine.evaluation(v)
    dl1 = basis_value_direction(a, v[0], dk[0], ds[0])
    dl2 = basis_value_direction(b, v[1], dk[1], ds[1])
    return l1 @ Y @ l2, dl1 @ Y @ l2 + l1 @ dY @ l2 + l1 @ Y @ dl2
