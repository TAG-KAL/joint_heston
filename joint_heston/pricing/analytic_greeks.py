"""Differentiate the actual propagated European payoff tensor in state coordinates."""

from dataclasses import replace

import numpy as np

from ..contracts import Option


def direct_greeks(pricer, o, S, v, side="right"):
    if (
        not isinstance(o, Option)
        or o.exercise
        or pricer.options._compressors
        or o.maturity <= 0
    ):
        raise ValueError("Positive maturity unreduced European required")
    if side not in ("left", "right"):
        raise ValueError("Choose derivative side at log-moneyness zero")
    base = pricer.options
    if base._parity(o):
        # The price is the put plus S exp(-qT) - K exp(-rT); only delta moves.
        out = direct_greeks(pricer, replace(o, kind="put"), S, v, side)
        out["value"] += base.parity_offset(o, S)
        out["delta"] += np.exp(-pricer.engine.params.q * o.maturity)
        return out
    stock, _fun, _left, _right = base._payoff(o)
    s = base.solver(stock)
    value = base.price(o, S, v)
    H = base._european_state(o)
    x = np.log(S / o.strike)
    log = s.log
    n = log.n
    h = log.scale
    raw = np.sqrt(h) * np.exp(-h * abs(x) / 2) * log.polys([h * abs(x)])[:, 0]
    e = (
        np.r_[raw, np.zeros(n)]
        if x > 0 or x == 0 and side == "right"
        else np.r_[np.zeros(n), raw]
    )
    L = e @ log.T
    raw_x = log.raw_derivative(e, transpose=True)
    Lx = raw_x @ log.T
    Lxx = log.raw_derivative(raw_x, transpose=True) @ log.T
    a, b = pricer.engine.evaluation(v)
    A, B = pricer.engine.bases
    da = A.D.T @ a
    db = B.D.T @ b
    dda = A.D.T @ da
    ddb = B.D.T @ db

    def ev(a, b, l):
        return float(np.einsum("i,j,k,ijk", a, b, l, H.coefficients))

    f = s.anchor(x, H.left, H.right) + ev(a, b, L)
    d = (
        (H.right - H.left)
        * np.exp(-0.5 * (x / s.width) ** 2)
        / (s.width * np.sqrt(2 * np.pi))
    )
    fx = d + ev(a, b, Lx)
    fxx = -x / s.width**2 * d + ev(a, b, Lxx)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
    grad = scale * np.array([ev(da, b, L), ev(a, db, L)])
    hess = scale * np.array(
        [[ev(dda, b, L), ev(da, db, L)], [ev(da, db, L), ev(a, ddb, L)]]
    )
    cross = (
        scale
        / S
        * np.array(
            [ev(da, b, Lx) + stock * ev(da, b, L), ev(a, db, Lx) + stock * ev(a, db, L)]
        )
    )
    return {
        "value": value,
        "delta": scale / S * (fx + stock * f),
        "gamma": scale / S**2 * (fxx + (2 * stock - 1) * fx),
        "variance_gradient": grad,
        "variance_hessian": hess,
        "spot_variance_cross": cross,
        "status": "ONE_SIDED_AT_BASIS_JOIN"
        if x == 0
        else "ANALYTIC_FINITE_STATE_GREEKS",
    }
