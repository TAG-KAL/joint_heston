"""Differentiate the same direct real-space finite observation chain.
Returns use analytic generator tangents; optional quote matrices and prior
sensitivities supplied by the caller in the same moving coordinates.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from ..differentiation.direct_operator import real_direction
from ..numerics.taylor import FIRST_ORDER_PAIRS, taylor_action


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
    ops = tuple(operators)
    ders = tuple(derivatives)
    scales = np.zeros(len(ops)) if log_scales is None else np.asarray(log_scales, float)
    if len(ops) != len(ders) or len(scales) != len(ops):
        raise ValueError("Invalid score chain")
    return _chain_score(len(ops), lambda i: (ops[i], ders[i], scales[i]), p0, dp0)


def _chain_score(count, observation, p0, dp0):
    p = np.asarray(p0, float).copy()
    dp = np.asarray(dp0, float).copy()
    if p.shape != dp.shape or abs(p[0] - 1) > 1e-8 or abs(dp[0]) > 1e-7:
        raise ValueError("Invalid score chain")
    hist = [p.copy()]
    norm = []
    scores = []
    ll = []
    for i in range(count):
        A, D, shift = observation(i)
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
        ll.append(np.log(z) + shift)
    beta = np.zeros_like(p)
    beta[0] = 1.0
    adj = 0.0
    for i in range(count - 1, -1, -1):
        A, D, _ = observation(i)
        adj += hist[i] @ D @ beta / norm[i]
        beta = A @ beta / norm[i]
    adj += dp0 @ beta
    return ScoreHistory(
        float(sum(ll)), np.array(scores), float(sum(scores)), p, dp, float(adj)
    )


def _directional_exponential(g, dg, X, tau, adjoint=False):
    seed = np.stack((X, np.zeros_like(X)))
    values = g.contour_components(
        seed, tau, ops=(None, dg), pairs=FIRST_ORDER_PAIRS, adjoint=adjoint
    )
    if values is not None:
        return values
    ops = (g.G, dg)

    def block(i, dense):
        op = ops[i].dense() if dense else ops[i].linear()
        return op.T if adjoint else op

    return taylor_action(
        FIRST_ORDER_PAIRS, seed, tau, [bool(op.groups) for op in ops], block, g.G.trace
    )


def return_kernel_direction(filter, direction, tau):
    """Derivative of the full finite return kernel."""
    if 2 * filter.generator.size * filter.n > filter.max_entries:
        raise ValueError("Return kernel components exceed configured storage budget")
    dg = real_direction(filter.generator, direction).G
    return _full_direction(filter, dg, tau)[1].copy()


def _full_direction(filter, dg, tau):
    X = np.kron(filter.log.values(0.0)[:, None], np.eye(filter.n))
    return tuple(
        y.reshape(filter.n, filter.log.dim, filter.n, order="F")
        for y in _directional_exponential(filter.generator, dg, X, tau)
    )


def _directed_operators(filter, dg, r, t):
    n = filter.n
    delta, ev = filter.log.values(0.0), filter.log.values(-r)

    def derivative(v, adjoint):
        start, end = (ev, delta) if adjoint else (delta, ev)
        X = np.kron(start[:, None], v.reshape(n, -1))
        Y = _directional_exponential(filter.generator, dg, X, t, adjoint)[1]
        return (end @ Y.reshape(len(end), -1)).reshape(v.shape)

    def operator(action):
        return LinearOperator(
            (n, n),
            matvec=lambda v: action(v, False),
            rmatvec=lambda v: action(v, True),
            dtype=float,
        )

    return (
        operator(lambda v, adj: filter.observation_action(r, t, v, adj)),
        operator(derivative),
    )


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
    dg = real_direction(filter.generator, direction).G if r.size else None
    matrices = filter._component_observation_plan(
        r,
        dt,
        2,
        lambda X, t: _directional_exponential(filter.generator, dg, X, t),
        lambda t: _full_direction(filter, dg, t),
    )

    def observation(i):
        pair = matrices(i)
        A, D = _directed_operators(filter, dg, r[i], dt[i]) if pair is None else pair
        s = 0.0
        if quote_updates and i in quote_updates:
            B, s = quote_updates[i]
            DB = (
                quote_derivatives[i]
                if quote_derivatives and i in quote_derivatives
                else np.zeros_like(B)
            )
            if isinstance(A, LinearOperator):
                B, DB = aslinearoperator(B), aslinearoperator(DB)
            D = D @ B + A @ DB
            A = A @ B
        return A, D, s

    return _chain_score(len(r), observation, p0, dp0)
