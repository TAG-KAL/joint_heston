"""Stationary mixed-mode balance."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .laguerre import Basis, variance_cutoffs


def stationary(P, n=24, measure="P", tol=1e-10):
    """Finite mixed-mode stationary balance in measure-specific basis; not a positive-density certificate."""
    if measure not in ("P", "Q"):
        raise ValueError("measure must be P or Q")
    kap = P.arr("kappa_p" if measure == "P" else "kappa_q")
    shape = variance_cutoffs(n)
    bs = tuple(Basis(f.k, f.alpha / k, m) for f, k, m in zip(P.factors, kap, shape))
    a, b = bs
    d = P.b * P.arr("sigma").prod()
    base = np.zeros(shape)
    base[0, 0] = 1
    if min(shape) == 1 or d == 0:
        return base, bs, 0.0
    den = np.arange(1, a.n)[:, None] * kap[0] + np.arange(1, b.n)[None, :] * kap[1]

    def B(X):
        return d * (a.P.T @ X @ b.P)[1:, 1:] / den

    def mv(x):
        X = np.zeros(shape)
        X[1:, 1:] = x.reshape(den.shape)
        return x - B(X).ravel()

    op = LinearOperator((den.size,) * 2, matvec=mv, dtype=float)
    rhs = B(base).ravel()
    x, info = gmres(op, rhs, rtol=tol, atol=tol * 1e-2)
    if info:
        raise RuntimeError(f"Stationary GMRES failed: {info}")
    base[1:, 1:] = x.reshape(den.shape)
    return base, bs, np.linalg.norm(mv(x) - rhs)
