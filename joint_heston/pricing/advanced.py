"""Multi-time direct pricing via common real-space semigroups and projections."""

from dataclasses import replace

import numpy as np

from ..contracts import Option
from ..model import Arguments
from .realspace import EventSolver


def chooser(pricer, c, S, v):
    P = pricer.params
    rem = c.maturity - c.choice
    return pricer.price(Option(c.strike, c.maturity, "call"), S, v) + np.exp(
        -P.q * rem
    ) * pricer.price(
        Option(c.strike * np.exp(-(P.r - P.q) * rem), c.choice, "put"), S, v
    )


def compound(pricer, c, S, v):
    P = pricer.params
    o = c.underlying
    K = o.strike
    T = c.exercise
    rem = o.maturity - T
    if T == 0:
        return float(
            max((pricer.price(o, S, v) - c.strike) * (1 if c.kind == "call" else -1), 0)
        )
    base = pricer.options
    short = replace(o, maturity=rem)
    stock, fun, left, right = base._payoff(short)
    s = base.solver(stock)
    H = s.propagate(s.terminal(fun, left, right), rem)
    share = o.kind == "call" and c.kind == "call"
    outer = base.solver(share)
    ratio = c.strike / K

    def payoff(v1, v2, x):
        a, b = pricer.engine.bases
        L = np.column_stack([s.log.values(z) for z in x.ravel()])
        A = a.values(v1.ravel())
        B = b.values(v2.ravel())
        val = s.anchor(x, H.left, H.right) + np.einsum(
            "ia,jb,kc,ijk->abc", A, B, L, H.coefficients, optimize=True
        )
        if share:
            return np.maximum(val - ratio * np.exp(-x), 0.0)
        cash = val * np.exp(x) if stock else val
        return np.maximum((cash - ratio) * (1 if c.kind == "call" else -1), 0.0)

    if share:
        tails = (0.0, np.exp(-P.q * rem))
    elif o.kind == "call":
        tails = (ratio, 0.0)
    else:
        tails = (
            max((np.exp(-P.r * rem) - ratio) * (1 if c.kind == "call" else -1), 0.0),
            ratio if c.kind == "put" else 0.0,
        )
    st = outer.terminal_state(payoff, *tails)
    return (S if share else K) * outer.value(outer.propagate(st, T), np.log(S / K), v)


def geometric_asian(pricer, c, S, v):
    E = pricer.engine
    P = pricer.params
    T = c.maturity
    settings = pricer.settings
    dates = np.r_[0.0, c.monitoring]
    intervals = []
    for i, t in enumerate(c.monitoring):
        dt = t - dates[i]
        rw = sum(c.weights[i:])
        if dt > 0:
            intervals.append((float(rw), float(dt)))
    # Bounded normalized put; each interval scales all log-return terms, including jumps.
    if len(intervals) == 1 and np.isclose(intervals[0][0], 1.0):
        return pricer.price(Option(c.strike, T, c.kind), S, v)
    solvers = {}
    st = None
    for rw, dt in reversed(intervals):
        if rw not in solvers:
            solvers[rw] = EventSolver(E, return_weight=rw, **settings)
        solver = solvers[rw]
        if st is None:
            st = solver.terminal(lambda x: -np.expm1(np.minimum(x, 0.0)), 1.0, 0.0)
        st = solver.propagate(st, dt)
    put = c.strike * solver.value(st, np.log(S / c.strike), v)
    if c.kind == "put":
        return put
    # Geometric weighted arithmetic expectation finite via weighted AM-GM
    # and stock first moments. Full finite multi-time moment propagation.
    X = E.schedule([(Arguments(z=w, omega=1), dt) for w, dt in intervals])
    a, b = E.evaluation(v)
    mean = S * float((a @ X @ b).real)
    return put + np.exp(-P.r * T) * (mean - c.strike)
