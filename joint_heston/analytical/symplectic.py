"""C.8 coupled interior reference."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm, expm_frechet

from .mobius import ReferenceError

_NODES, _WEIGHTS = leggauss(8)
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2  # Gauss-Legendre on [0, 1]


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


def _panel_propagators(H, h):
    return np.array([expm(x * h * H) for x in (*_NODES, 1.0)])


def _bulk_path(H, W, S0, t, panels):
    """Chronological composition (C.8.6d, C.8.8c) over equal panels.

    Returns (continuous log det Y(t), int_0^t tr(W S), S(t)). log det Y telescopes
    through the denominator cocycle, so only near-identity per-panel
    determinants are logged, with their phase followed through the Gauss nodes.
    If a phase step is too large to follow, returns that step instead.
    """
    h = t / panels
    M = _panel_propagators(H, h)
    w = np.diag(W)
    S, logdet, shape = S0, 0j, 0j
    for _ in range(panels):
        X = M[:, :2, :2] @ S + M[:, :2, 2:]
        Y = M[:, 2:, :2] @ S + M[:, 2:, 2:]
        if not np.isfinite(Y).all() or (
            np.linalg.svd(Y, compute_uv=False)[:, -1].min() < 1e-12
        ):
            raise ReferenceError("Symplectic Riccati chart singular")
        Ss = np.linalg.solve(Y.transpose(0, 2, 1), X.transpose(0, 2, 1))
        Ss = Ss.transpose(0, 2, 1)
        det = np.linalg.det(Y)
        phase = np.unwrap(np.angle(np.r_[1, det]))
        jump = np.max(abs(np.diff(phase)))
        if jump > 0.5:
            return jump
        logdet += np.log(abs(det[-1])) + 1j * phase[-1]
        shape += h * (_WEIGHTS @ (Ss[:-1, [0, 1], [0, 1]] @ w))
        S = (Ss[-1] + Ss[-1].T) / 2
    return logdet, shape, S


def bulk(P, c, p, t, *, rtol=1e-12):
    """Interior reference, not the full correlated transform (C.8.7b).

    A0 = t j - log det Y / 2 - t tr K / 2 + int_0^t tr(W S), W = diag(beta - sigma^2/4).
    The determinant term is exact; the shape integral vanishes at critical shape
    and is proportional to the determinant term when W = lambda D (C.8.7f).
    Otherwise it is integrated by panel Gauss-Legendre quadrature on the exact
    Möbius trajectory, refined until two panel counts agree to ``rtol``.
    """
    H, D, K, _Q = hamiltonian(P, c)
    S0 = np.diag(p).astype(complex)
    if t == 0:
        return 0j, S0
    W = np.diag(P.arr("beta") - P.arr("sigma") ** 2 / 4)
    lam = W[0, 0] / D[0, 0]
    proportional = np.allclose(W, lam * D, rtol=1e-13, atol=0)
    # One panel per unit of t times the spectral radius; refined below if needed.
    panels = max(1, int(np.ceil(t * np.abs(np.linalg.eigvals(H)).max())))
    previous = None
    for level in range(12):
        path = _bulk_path(H, W, S0, t, panels)
        if not isinstance(path, tuple):
            # A half-turn of det Y that survives refinement is a sign change
            # through zero: a real pole of the Riccati chart on the path.
            if path > 3 and level >= 3:
                raise ReferenceError("Symplectic Riccati chart singular")
        else:
            logdet, shape, S = path
            trace = -logdet / 2 - t * np.trace(K) / 2  # int_0^t tr(D S), C.8.7a
            if proportional:
                shape = lam * trace
                break
            if previous is not None and abs(shape - previous) <= rtol * max(
                1, abs(shape)
            ):
                break
            previous = shape
        panels *= 2
    else:
        raise ReferenceError("Symplectic bulk quadrature did not converge")
    return t * c.j + trace + shape, S


def schedule(matrices):
    out = np.eye(matrices[0].shape[0], dtype=complex)
    for M in matrices:
        out = out @ M
    return out


def frechet(A, dA, t):
    return expm_frechet(t * A, t * dA, compute_expm=False)
