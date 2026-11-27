"""Stationary mixed-mode balance."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .laguerre import Basis


def stationary(P, n=24, measure="P", tol=1e-10):
    """Finite mixed-mode stationary balance in measure-specific basis; not a positive-density certificate."""
    if measure not in ("P", "Q"):
        raise ValueError("measure must be P or Q")
    kap = P.arr("kappa_p" if measure == "P" else "kappa_q")
    bs = tuple(Basis(f.k, f.alpha / k, n) for f, k in zip(P.factors, kap))
    a, b = bs
    d = P.b * P.arr("sigma").prod()
    base = np.zeros((n, n))
    base[0, 0] = 1
    if n == 1 or d == 0:
        return base, bs, 0.0
    den = np.arange(1, n)[:, None] * kap[0] + np.arange(1, n)[None, :] * kap[1]

    def B(X):
        return d * (a.P.T @ X @ b.P)[1:, 1:] / den

    def mv(x):
        X = np.zeros((n, n))
        X[1:, 1:] = x.reshape(n - 1, n - 1)
        return x - B(X).ravel()

    op = LinearOperator(((n - 1) ** 2,) * 2, matvec=mv, dtype=float)
    rhs = B(base).ravel()
    x, info = gmres(op, rhs, rtol=tol, atol=tol * 1e-2)
    if info:
        raise RuntimeError(f"Stationary GMRES failed: {info}")
    base[1:, 1:] = x.reshape(n - 1, n - 1)
    return base, bs, np.linalg.norm(mv(x) - rhs)
