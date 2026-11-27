"""Arithmetic Asian via homogeneous remaining-strike state.

For a bounded put, R=K-accrued. If R>0 use x=log(S/R) and normalize
by R. At a fixing w, R' = R-wS; the exact backward insertion is
(1-w exp(x))_+ h(x-log(1-w exp(x)),v), interpreted as zero for R'<=0.
No accumulator interpolation or fourth tensor axis is needed. Calls are
obtained by exact parity. Nonnegative weights and deterministic fixings.
"""

import numpy as np

from ..contracts import Option
from .accumulator import last_two_fixings, log_values, split_rule
from .path_spectral import PathResult
from .realspace import BoundedState


def remaining_strike_insert(s, st, weight, nodes=24):
    if not np.isfinite(weight) or weight < 0 or nodes < 4:
        raise ValueError("Invalid homogeneous event")
    if weight == 0:
        return st
    cutoff = -np.log(weight)
    at_money = -np.log1p(weight)
    x, w = split_rule(
        -s.extent, s.extent, [0.0, cutoff, at_money], nodes, max_panel=8 / s.log.scale
    )
    L = log_values(s.log, x)
    # expm1 near cutoff avoids catastrophic subtraction.
    f = -np.expm1(np.minimum(x - cutoff, 0.0))
    ok = x < cutoff
    H = np.zeros(s.generator.G.shape[:2] + (len(x),))
    if np.any(ok):
        y = x[ok] - np.log(f[ok])
        Ly = log_values(s.log, y)
        H[:, :, ok] = f[ok] * (
            np.einsum("ijk,kq->ijq", st.coefficients, Ly, optimize=True)
            + s.generator.one[:, :, None] * s.anchor(y, st.left, st.right)
        )
    H -= s.generator.one[:, :, None] * s.anchor(x, st.left, 0.0)
    coef = np.einsum("kq,ijq,q->ijk", L, H, w, optimize=True)
    return BoundedState(coef, st.left, 0.0)


def homogeneous_asian(pricer, c, S, v, event_nodes=24):
    P = pricer.params
    K = c.strike
    T = c.maturity
    disc = np.exp(-P.r * T)
    mean = c.accrued + S * sum(
        w * np.exp((P.r - P.q) * t) for w, t in zip(c.weights, c.monitoring)
    )
    parity = disc * (mean - K)
    R = K - c.accrued
    fixes = [(t, w) for t, w in zip(c.monitoring, c.weights) if w > 0]
    # Known current fixings can be absorbed exactly rather than projected.
    if fixes and fixes[0][0] == 0:
        R -= fixes[0][1] * S
        fixes = fixes[1:]
    if R <= 0:
        put = 0.0
        status = "EXACT_LINEAR_PAYOFF"
    elif not fixes:
        put = disc * R
        status = "EXACT_FIXED_PAYOFF"
    elif len(fixes) == 1:
        t, w = fixes[0]
        put = w * pricer.price(Option(R / w, t, "put"), S, v) * np.exp(-P.r * (T - t))
        status = "SINGLE_FIXING"
    else:
        s, st = homogeneous_state(pricer, fixes, T, event_nodes)
        put = R * s.value(st, np.log(S / R), v)
        status = (
            "HOMOGENEOUS_REMAINING_STRIKE"
            if len(fixes) > 2
            else "LAST_FIXING_ELIMINATED"
        )
    return PathResult(
        float(put + (parity if c.kind == "call" else 0.0)),
        status,
        0,
        notes="Exact remaining-strike reduction; finite log/variance/event projection error remains. No accumulator grid.",
    )


def homogeneous_continuous_asian(pricer, c, S, v, fixings=16, event_nodes=24):
    from ..contracts.extended import ArithmeticAsian

    if fixings < 2:
        raise ValueError("At least two trapezoidal intervals")
    t = np.linspace(c.average_start, c.maturity, fixings + 1)
    w = np.full(len(t), c.remaining_weight / fixings)
    w[[0, -1]] *= 0.5
    r = homogeneous_asian(
        pricer,
        ArithmeticAsian(c.strike, tuple(t), c.kind, tuple(w), c.accrued),
        S,
        v,
        event_nodes,
    )
    # Use exact continuous-average parity, not the quadrature mean for calls.
    if c.kind == "call":
        P = pricer.params
        d = P.r - P.q
        mean = c.accrued + S * c.remaining_weight * np.exp(d * c.average_start) * (
            np.expm1(d * (c.maturity - c.average_start))
            / (d * (c.maturity - c.average_start))
            if d
            else 1.0
        )
        discrete = c.accrued + S * np.dot(w, np.exp(d * t))
        val = r.value + np.exp(-P.r * c.maturity) * (mean - discrete)
    else:
        val = r.value
    return PathResult(
        float(val),
        "HOMOGENEOUS_TRAPEZOIDAL_ASIAN",
        fixings,
        notes="Fixing-grid approximation to continuous average; refine time, log/variance and event quadrature independently.",
    )


def homogeneous_state(pricer, fixes, T, event_nodes=24):
    """Cache normalized payoff state; independent of spot, strike, accrued amount
    and conditional variances. Reusable across a strike/variance grid."""
    s = pricer.options.solver(False)
    key = ("homogeneous_asian", tuple(fixes), T, event_nodes)
    if key not in s._cache:
        (t1, w1), (t2, w2) = fixes[-2:]
        st = last_two_fixings(s, [0.0], w1, w2, t2 - t1, T - t2, event_nodes)[0]
        last = t1
        for time, weight in reversed(fixes[:-2]):
            st = s.propagate(st, last - time)
            st = remaining_strike_insert(s, st, weight, event_nodes)
            last = time
        s._cache[key] = s.propagate(st, last)
    return s, s._cache[key]
