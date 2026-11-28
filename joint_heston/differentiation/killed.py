"""Structural jets of the actual continuous killed-domain barrier solver."""

from dataclasses import replace

import numpy as np

from ..pricing.continuous import DirichletLogBasis
from ..pricing.realspace import RealGenerator
from .real_jets import RealJet, batch_action
from .second_order import Jet, SecondSensitivity


def barrier_jet(
    pricer,
    c,
    S,
    V,
    d,
    e,
    mixed=None,
    modes=24,
    nodes=160,
    remote_width=2.0,
    vanilla=None,
):
    P = pricer.params
    o = c.option
    E = pricer.engine
    x = np.log(S / o.strike)
    lo = None if c.lower is None else np.log(c.lower / o.strike)
    hi = None if c.upper is None else np.log(c.upper / o.strike)
    hit = (lo is not None and x <= lo) or (hi is not None and x >= hi)
    l = lo if lo is not None else min(0.0, hi) - remote_width
    h = hi if hi is not None else max(0.0, lo) + remote_width
    stock, fun, _, _ = pricer.options._payoff(o)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash

    def base():
        if o.maturity == 0:
            return Jet(np.full(len(V.v), scale * float(fun(np.asarray(x)))))
        if vanilla is not None:
            return vanilla()
        u, offset = o, 0.0
        if pricer.options._parity(o):
            # Match pricing: call = put + offset constant in natural coordinates.
            u, offset = replace(o, kind="put"), pricer.options.parity_offset(o, S)
        ustock, ufun, uleft, uright = pricer.options._payoff(u)
        uscale = S if ustock else u.strike if u.payoff == "vanilla" else u.cash
        s = pricer.options.solver(ustock)
        R = RealJet(s.generator, d, e, mixed)
        Y = R.european_coefficients(s, u, ufun, uleft, uright)
        return (
            uscale
            * np.exp(-s.generator.discount * u.maturity)
            * R.evaluate(Y, s, x, V, uleft, uright)
            + offset
        )

    if hit:
        return (
            base()
            if c.knock == "in"
            else Jet(np.full(len(V.v), c.rebate * np.exp(-P.r * o.maturity)))
        )
    if not l < x < h:
        raise ValueError("State outside artificial remote domain")
    if o.maturity == 0:
        return Jet(
            np.full(
                len(V.v), scale * float(fun(np.asarray(x))) if c.knock == "out" else 0.0
            )
        )
    B = DirichletLogBasis(l, h, modes, nodes)

    def calc(stock, fun):
        G = RealGenerator(E, B, stock=stock)
        R = RealJet(G, d, e, mixed)
        X = G.one[:, :, None] * B.project(fun, (0.0,))
        Y = batch_action(R.ops, X.ravel(order="F")[:, None], o.maturity)
        Y = Jet.pack([z.reshape(G.G.shape, order="F") for z in Y.a])
        a = R.a.values(V[:, 0])
        b = R.b.values(V[:, 1])
        return np.exp(-G.discount * o.maturity) * (
            Y[:, :, :, None]
            * a[:, None, None, :]
            * b[None, :, None, :]
            * B.values(x)[None, None, :, None]
        ).sum(axis=0).sum(axis=0).sum(axis=0)

    out = scale * calc(stock, fun)
    if c.knock == "in":
        return base() - out
    return (
        out
        + c.rebate
        * (np.exp(-P.r * o.maturity) - calc(False, lambda x: np.ones_like(x)))
        if c.rebate
        else out
    )


def continuous_barrier_second(
    pricer, c, S, v, direction_x, direction_y=None, **settings
):
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    out = barrier_jet(pricer, c, S, Jet(np.asarray([v], float)), d, e, **settings)[0]
    return SecondSensitivity(
        float(out.v), float(out.a[2]), float(out.a[1]), float(out.a[3]), "direct killed"
    )
