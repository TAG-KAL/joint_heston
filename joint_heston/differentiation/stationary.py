"""Differentiate finite mixed-mode stationary balance, no simulated prehistory."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from ..spectral import stationary
from .structural import basis_direction


def stationary_direction(P, n, direction, measure="P", tol=1e-10):
    d = np.asarray(direction, float)
    if d.shape != (19,) or measure not in ("P", "Q"):
        raise ValueError("Invalid stationary direction")
    X, bases, _ = stationary(P, n, measure, tol)
    parts = d[:10].reshape(2, 5)
    dkp, dk, ds, _, dkq = parts.T
    kp = P.arr("kappa_p")
    kq = P.arr("kappa_q")
    s = P.arr("s")
    sig = P.arr("sigma")
    dsig = sig / 2 * (dkp / kp + ds / s)
    kap = kp if measure == "P" else kq
    dka = dkp if measure == "P" else dkq
    dscale = ds if measure == "P" else (dkp * s + kp * ds) / kq - kp * s * dkq / kq**2
    P1, P2 = [b.P for b in bases]
    dP1, dP2 = [basis_direction(b, kk, ss)[-1] for b, kk, ss in zip(bases, dk, dscale)]
    coeff = P.b * sig.prod()
    dc = d[11] * sig.prod() + P.b * (dsig[0] * sig[1] + sig[0] * dsig[1])
    i, j = (np.arange(1, m) for m in X.shape)
    den = i[:, None] * kap[0] + j[None, :] * kap[1]
    dden = i[:, None] * dka[0] + j[None, :] * dka[1]
    out = np.zeros_like(X)
    if den.size == 0:
        return X, out
    raw = P1.T @ X @ P2
    raw_d = dP1.T @ X @ P2 + P1.T @ X @ dP2
    rhs = ((dc * raw + coeff * raw_d)[1:, 1:] - dden * X[1:, 1:]) / den

    def mv(y):
        Y = np.zeros_like(X)
        Y[1:, 1:] = y.reshape(den.shape)
        return y - (coeff * (P1.T @ Y @ P2)[1:, 1:] / den).ravel()

    op = LinearOperator((den.size,) * 2, matvec=mv, dtype=float)
    x, info = gmres(op, rhs.ravel(), rtol=tol, atol=tol * 1e-2)
    if info:
        raise RuntimeError("Stationary derivative GMRES failed")
    out[1:, 1:] = x.reshape(den.shape)
    return X, out
