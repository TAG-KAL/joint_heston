"""C.8 coupled interior reference."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, expm_frechet

from .mobius import ReferenceError


def hamiltonian(P, c):
    sig = P.arr("sigma")
    D = np.array([[sig[0] ** 2, c.d12], [c.d12, sig[1] ** 2]]) / 4
    K = np.array([[c.b[0], c.ell21], [c.ell12, c.b[1]]], complex) / 2
    Q = np.array([[c.c[0], c.cross / 2], [c.cross / 2, c.c[1]]], complex)
    return np.block([[K.T, Q], [-2 * D, -K]]), D, K, Q


def mobius(M, S0):
    X = M[:2, :2] @ S0 + M[:2, 2:]
    Y = M[2:, :2] @ S0 + M[2:, 2:]
    if np.linalg.svd(Y, compute_uv=False)[-1] < 1e-12:
        raise ReferenceError("Symplectic Riccati chart singular")
    return np.linalg.solve(Y.T, X.T).T, Y


def bulk(P, c, p, t):
    """Interior reference, not the full correlated transform. Normalize along the matrix path."""
    H, D, _K, _Q = hamiltonian(P, c)
    S0 = np.diag(p).astype(complex)
    S, _Y = mobius(expm(t * H), S0)

    def rhs(s, y):
        S1, _ = mobius(expm(s * H), S0)
        return [
            c.j
            + np.trace(D @ S1)
            + np.dot(P.arr("beta") - P.arr("sigma") ** 2 / 4, np.diag(S1))
        ]

    sol = solve_ivp(rhs, (0, t), [0j], rtol=1e-9, atol=1e-11) if t else None
    if sol is not None and not sol.success:
        raise ReferenceError(sol.message)
    return (sol.y[0, -1] if sol else 0j), S


def schedule(matrices):
    out = np.eye(matrices[0].shape[0], dtype=complex)
    for M in matrices:
        out = out @ M
    return out


def frechet(A, dA, t):
    return expm_frechet(t * A, t * dA, compute_expm=False)
