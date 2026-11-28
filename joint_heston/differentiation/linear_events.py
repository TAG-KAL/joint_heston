"""Matched structural jets of linear barrier events and tail-integrated lookbacks.
All dates, price levels, truncation and quadrature settings are held fixed.
No differentiation of an exercise active set; exercise-bearing barriers rejected.
"""

from dataclasses import replace

import numpy as np
from scipy.special import roots_legendre

from ..contracts import Barrier, Option
from ..contracts.continuous import ContinuousBarrier
from ..contracts.extended import ContinuousLookback, DiscreteLookback
from ..pricing.realspace import BoundedState
from .direct_second import propagate
from .killed import barrier_jet
from .real_jets import RealJet
from .second_order import Jet, SecondSensitivity


def discrete_barrier_jet(pricer, c, S, V, d, e, mixed=None, cache=None):
    o = c.option
    P = pricer.params
    if o.exercise or pricer.options._compressors:
        raise ValueError(
            "Linear barrier derivatives require uncompressed, non-exercise contract"
        )
    x = np.log(S / o.strike)
    lo = None if c.lower is None else np.log(c.lower / o.strike)
    hi = None if c.upper is None else np.log(c.upper / o.strike)
    hit = 0 in c.monitoring and (
        (lo is not None and x <= lo) or (hi is not None and x >= hi)
    )
    stock, fun, l, r = pricer.options._payoff(o)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
    cache = {} if cache is None else cache

    def val(stock, fun, left, right, dates, lo, hi, key):
        s = pricer.options.solver(stock)
        rk = ("linear_realjet", stock)
        if rk not in cache:
            cache[rk] = RealJet(s.generator, d, e, mixed)
        J = cache[rk]
        key = ("linear_event", stock, o.maturity, dates, lo, hi, key)
        if key not in cache:
            Y = Jet(s.terminal(fun, left, right).coefficients)
            last = o.maturity
            l, r = left, right

            def step(Y, l, r, t):
                if t == 0:
                    return Y, l, r
                f = J.source(s, l, r)
                df = np.exp(-s.generator.discount * t)
                return (
                    propagate(J.ops, [a.ravel(order="F") for a in f.a], Y, t) * df,
                    l * df,
                    r * df,
                )

            for t in reversed(tuple(z for z in dates if z > 0)):
                Y, l, r = step(Y, l, r, last - t)
                last = t
                rows = [
                    s.mask(
                        BoundedState(a, l if j == 0 else 0.0, r if j == 0 else 0.0),
                        lo,
                        hi,
                    )
                    for j, a in enumerate(Y.a)
                ]
                Y = Jet.pack([z.coefficients for z in rows])
                l, r = rows[0].left, rows[0].right
            cache[key] = step(Y, l, r, last)
        Y, l, r = cache[key]
        return J.evaluate(Y, s, x, V, l, r)

    def vanilla():
        if o.maturity == 0:
            return Jet(np.full(len(V.v), scale * float(fun(np.asarray(x)))))
        if pricer.options._parity(o):
            # Match pricing: call = put + offset constant in natural coordinates.
            put = replace(o, kind="put")
            ps, pf, pl, pr = pricer.options._payoff(put)
            return put.strike * val(
                ps, pf, pl, pr, (), None, None, (put.kind, put.payoff)
            ) + pricer.options.parity_offset(o, S)
        return scale * val(stock, fun, l, r, (), None, None, (o.kind, o.payoff))

    if hit:
        return (
            vanilla()
            if c.knock == "in"
            else Jet(np.full(len(V.v), c.rebate * np.exp(-P.r * o.maturity)))
        )
    if o.maturity == 0:
        return vanilla() if c.knock == "out" else Jet(np.zeros(len(V.v)))
    out = scale * val(stock, fun, l, r, c.monitoring, lo, hi, (o.kind, o.payoff))
    if c.knock == "in":
        return vanilla() - out
    if c.rebate:
        out += c.rebate * (
            np.exp(-P.r * o.maturity)
            - val(
                False,
                lambda x: np.ones_like(x),
                1.0,
                1.0,
                c.monitoring,
                lo,
                hi,
                "survival",
            )
        )
    return out


def lookback_jet(
    pricer,
    c,
    S,
    V,
    d,
    e,
    mixed=None,
    nodes=None,
    upper_multiple=3.0,
    barrier_modes=24,
    barrier_nodes=160,
    remote_width=2.0,
    moment_order=1.5,
    cache=None,
):
    continuous = isinstance(c, ContinuousLookback)
    nodes = (12 if continuous else 16) if nodes is None else nodes
    if (
        not isinstance(c, (DiscreteLookback, ContinuousLookback))
        or nodes < 4
        or upper_multiple <= 1
        or moment_order <= 1
    ):
        raise ValueError("Invalid lookback jet controls")
    K, T = c.strike, c.maturity
    call = c.kind == "call"
    past = c.past_extreme
    if continuous:
        past = max(S, past or S) if call else min(S, past or S)
    lo = max(K, past or K) if call else 0.0
    hi = lo * upper_multiple if call else min(K, past or K)
    fixed = max((past or K) - K, 0.0) if call else max(K - (past or K), 0.0)
    q, w = roots_legendre(nodes)
    levels = (hi + lo) / 2 + (hi - lo) * q / 2
    o = Option(K, T, "call", "cash_digital", cash=0.0)
    Y = Jet(np.full(len(V.v), np.exp(-pricer.params.r * T) * fixed))
    cache = {} if cache is None else cache
    for h, weight in zip(levels, w):
        bounds = {
            "lower": None if call else float(h),
            "upper": float(h) if call else None,
            "rebate": 1.0,
        }
        A = (
            barrier_jet(
                pricer,
                ContinuousBarrier(o, **bounds),
                S,
                V,
                d,
                e,
                mixed,
                modes=barrier_modes,
                nodes=barrier_nodes,
                remote_width=remote_width,
            )
            if continuous
            else discrete_barrier_jet(
                pricer, Barrier(o, c.monitoring, **bounds), S, V, d, e, mixed, cache
            )
        )
        Y += ((hi - lo) / 2 * weight) * A
    return Y


def linear_event_second(pricer, c, S, v, direction_x, direction_y=None, **settings):
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,):
        raise ValueError("19 natural directions required")
    V = Jet(np.asarray([v], float))
    out = (
        discrete_barrier_jet(pricer, c, S, V, d, e, **settings)
        if isinstance(c, Barrier)
        else lookback_jet(pricer, c, S, V, d, e, **settings)
    )[0]
    return SecondSensitivity(
        float(out.v),
        float(out.a[2]),
        float(out.a[1]),
        float(out.a[3]),
        "linear_event_tail",
    )
