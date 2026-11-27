"""Analytic structural gradients/Hessians of homogeneous Asian payoff recursion.
All fixing maps are linear in the bounded continuation state and independent
of structural parameters. Differentiate the SAME real-space propagator and
its affine anchor source, then apply the fixing maps to each Taylor component.
The two variance basis evaluations may themselves be jets (quote quadrature).
"""

import numpy as np

from ..contracts import Option
from ..contracts.extended import ArithmeticAsian, ContinuousAsian
from ..pricing.accumulator import last_two_from_base
from ..pricing.homogeneous_asian import remaining_strike_insert
from ..pricing.realspace import BoundedState
from .direct_second import propagate
from .real_jets import RealJet
from .second_order import Jet, SecondSensitivity


def asian_jet(
    pricer, c, S, V, d, e, mixed=None, event_nodes=24, fixings=16, cache=None
):
    P = pricer.params
    if isinstance(c, ContinuousAsian):
        if fixings < 2:
            raise ValueError("At least two trapezoidal intervals")
        times = np.linspace(c.average_start, c.maturity, fixings + 1)
        weights = np.full(len(times), c.remaining_weight / fixings)
        weights[[0, -1]] *= 0.5
        discrete = ArithmeticAsian(
            c.strike, tuple(times), c.kind, tuple(weights), c.accrued
        )
        out = asian_jet(
            pricer, discrete, S, V, d, e, mixed, event_nodes, fixings, cache
        )
        if c.kind == "call":
            b = P.r - P.q
            mean = c.accrued + S * c.remaining_weight * np.exp(b * c.average_start) * (
                np.expm1(b * (c.maturity - c.average_start))
                / (b * (c.maturity - c.average_start))
                if b
                else 1.0
            )
            m = c.accrued + S * np.dot(weights, np.exp(b * times))
            out += np.exp(-P.r * c.maturity) * (mean - m)
        return out
    if not isinstance(c, ArithmeticAsian):
        raise TypeError("Homogeneous arithmetic Asian required")
    T = c.maturity
    R = c.strike - c.accrued
    disc = np.exp(-P.r * T)
    mean = c.accrued + S * sum(
        w * np.exp((P.r - P.q) * t) for w, t in zip(c.weights, c.monitoring)
    )
    parity = disc * (mean - c.strike) if c.kind == "call" else 0.0
    fs = [(t, w) for t, w in zip(c.monitoring, c.weights) if w > 0]
    if fs and fs[0][0] == 0:
        R -= fs[0][1] * S
        fs = fs[1:]
    if R <= 0:
        return Jet(np.full(len(V.v), parity))
    if not fs:
        return Jet(np.full(len(V.v), disc * R + parity))
    cache = {} if cache is None else cache
    s = pricer.options.solver(False)
    if "asian_realjet" not in cache:
        cache["asian_realjet"] = RealJet(s.generator, d, e, mixed)
    J = cache["asian_realjet"]
    if len(fs) == 1:
        t, w = fs[0]
        key = ("asian_single", t)
        if key not in cache:
            put = lambda x: -np.expm1(np.minimum(x, 0.0))
            cache[key] = J.european_coefficients(s, Option(1, t, "put"), put, 1.0, 0.0)
        return (
            R * disc * J.evaluate(cache[key], s, np.log(S * w / R), V, 1.0, 0.0)
            + parity
        )
    key = ("asian_state", tuple(fs), T, event_nodes)
    if key not in cache:

        def step(Y, l, r, t):
            if t == 0:
                return Y, l, r
            F = J.source(s, l, r)
            df = np.exp(-P.r * t)
            Y = propagate(J.ops, [a.ravel(order="F") for a in F.a], Y, t) * df
            return Y, l * df, r * df

        def event(Y, l, r, fn):
            ss = [
                fn(BoundedState(a, l if i == 0 else 0.0, r if i == 0 else 0.0))
                for i, a in enumerate(Y.a)
            ]
            return Jet.pack([z.coefficients for z in ss]), ss[0].left, ss[0].right

        (t1, w1), (t2, w2) = fs[-2:]
        put = lambda x: -np.expm1(np.minimum(x, 0.0))
        Y = Jet(s.terminal(put, 1.0, 0.0).coefficients)
        Y, l, r = step(Y, 1.0, 0.0, t2 - t1)
        Y, l, r = event(
            Y,
            l,
            r,
            lambda st: last_two_from_base(s, st, [0.0], w1, w2, T - t2, event_nodes)[0],
        )
        last = t1
        for time, weight in reversed(fs[:-2]):
            Y, l, r = step(Y, l, r, last - time)
            Y, l, r = event(
                Y,
                l,
                r,
                lambda st, weight=weight: remaining_strike_insert(
                    s, st, weight, event_nodes
                ),
            )
            last = time
        cache[key] = step(Y, l, r, last)
    Y, l, r = cache[key]
    return R * J.evaluate(Y, s, np.log(S / R), V, l, r) + parity


def asian_second(
    pricer,
    c,
    S,
    v,
    direction_x,
    direction_y=None,
    event_nodes=24,
    fixings=16,
    asian_method=None,
    accumulator_nodes=None,
):
    if (
        asian_method
        or ("accumulator" if accumulator_nodes is not None else "homogeneous")
    ) != "homogeneous":
        raise ValueError(
            "Analytic Asian derivatives require the homogeneous pricing method"
        )
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,) or not np.isfinite([d, e]).all():
        raise ValueError("Natural-coordinate directions required")
    from ..model import state

    V = Jet(np.array([state(v)]))
    out = asian_jet(pricer, c, S, V, d, e, event_nodes=event_nodes, fixings=fixings)[0]
    return SecondSensitivity(
        float(out.a[0]),
        float(out.a[2]),
        float(out.a[1]),
        float(out.a[3]),
        "homogeneous_asian",
    )
