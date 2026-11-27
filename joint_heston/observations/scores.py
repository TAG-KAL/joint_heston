"""Differentiate the same direct real-space finite observation chain.
Returns use analytic generator tangents; optional quote matrices and prior
sensitivities supplied by the caller in the same moving coordinates.
"""

from dataclasses import dataclass

import numpy as np

from ..differentiation.direct_operator import real_direction
from ..differentiation.matched import tangent_action


@dataclass(frozen=True)
class ScoreHistory:
    log_likelihood: float
    contributions: np.ndarray
    score: float
    posterior: np.ndarray
    posterior_tangent: np.ndarray
    adjoint_score: float


def normalized_chain_score(operators, derivatives, p0, dp0, log_scales=None):
    """Differentiate finite likelihood and posterior normalization. Also compute
    the scalar reverse-adjoint score independently on the same operator chain.
    Derivative matrices include any derivative of the likelihood scaling,
    while log_scales are just the base log scales.
    """
    p = np.asarray(p0, float).copy()
    dp = np.asarray(dp0, float).copy()
    hist = [p.copy()]
    norm = []
    scores = []
    ll = []
    ops = tuple(operators)
    ders = tuple(derivatives)
    scales = np.zeros(len(ops)) if log_scales is None else np.asarray(log_scales, float)
    if (
        len(ops) != len(ders)
        or len(scales) != len(ops)
        or p.shape != dp.shape
        or abs(p[0] - 1) > 1e-8
        or abs(dp[0]) > 1e-7
    ):
        raise ValueError("Invalid score chain")
    for i, (A, D) in enumerate(zip(ops, ders)):
        y = A.T @ p
        dy = D.T @ p + A.T @ dp
        z = y[0]
        dz = dy[0]
        if z <= 0 or not np.isfinite(z):
            raise ValueError("Nonpositive observation evidence")
        p = y / z
        dp = (dy - p * dz) / z
        hist.append(p.copy())
        norm.append(z)
        scores.append(dz / z)
        ll.append(np.log(z) + scales[i])
    beta = np.zeros_like(p)
    beta[0] = 1.0
    adj = 0.0
    for i in range(len(ops) - 1, -1, -1):
        adj += hist[i] @ ders[i] @ beta / norm[i]
        beta = ops[i] @ beta / norm[i]
    adj += dp0 @ beta
    return ScoreHistory(
        float(sum(ll)), np.array(scores), float(sum(scores)), p, dp, float(adj)
    )


def return_kernel_direction(filter, direction, tau):
    """Derivative of one cached direct transition kernel (multiple RHS action)."""
    g = filter.generator
    dg = real_direction(g, direction).G
    X = np.kron(filter.log.values(0.0)[:, None], np.eye(filter.n))
    _, dY = tangent_action(g.G.linear(), dg.linear(), X, np.zeros_like(X), tau)
    return dY.reshape(filter.n, filter.log.dim, filter.n, order="F")


def direct_filter_score(
    filter,
    returns,
    durations,
    p0,
    dp0,
    direction,
    quote_updates=None,
    quote_derivatives=None,
):
    """Analytic direct return score; concurrent quote operator directions optional."""
    r = np.asarray(returns, float)
    dt = np.broadcast_to(durations, r.shape)
    kernels = {}
    ops = []
    ders = []
    scales = []
    for i, (x, t) in enumerate(zip(r, dt)):
        A = filter.observation(x, t)
        if t not in kernels:
            kernels[t] = return_kernel_direction(filter, direction, t)
        D = np.einsum("ikj,k->ij", kernels[t], filter.log.values(-x))
        s = 0.0
        if quote_updates and i in quote_updates:
            B, s = quote_updates[i]
            DB = (
                quote_derivatives[i]
                if quote_derivatives and i in quote_derivatives
                else np.zeros_like(B)
            )
            D = D @ B + A @ DB
            A = A @ B
        ops.append(A)
        ders.append(D)
        scales.append(s)
    return normalized_chain_score(ops, ders, p0, dp0, scales)
