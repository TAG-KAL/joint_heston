"""Matched jets for discrete sampled realized variance swaps and options.
The exact first moment uses mixed structural/return Taylor propagation.
The bounded put uses the SAME return-kernel insertion weights as valuation.
"""

import numpy as np

from ..observations.direct_filter import DirectReturnFilter
from ..pricing.accumulator import variance_insertion_weights
from ..statistics.jets import Series, _jet_action
from .real_jets import RealJet
from .second_order import RING, Jet, SecondSensitivity, _tensor, parameters
from .variance_jets import QMomentJet


def squared_return_jet(M, dt):
    _kp, _k, s, rho, _kq, aa, _bb, c12, c21, _lp, lq, sj, mu, _m, sig, *_ = M.p
    a, b = M.a, M.b
    I = np.eye(a.n)
    G, *_ = M.operators(0.0)
    sh = G[0].shape
    eta = rho * sig
    drift = M.E.params.r - M.E.params.q - lq * ((mu + sj * sj / 2).exp() - 1) + lq * mu
    D = _tensor(
        sh,
        [
            (1, eta[0] * a.T - 0.5 * s[0] * a.J, I),
            (1, I, eta[1] * b.T - 0.5 * s[1] * b.J),
            (drift, I, I),
            (-aa, a.R, b.R),
            (c12 * sig[1], a.R, b.P),
            (c21 * sig[0], a.P, b.R),
        ],
    )
    H = _tensor(
        sh,
        [
            (0.5, s[0] * a.J, I),
            (0.5, I, s[1] * b.J),
            (0.5 * lq * (sj * sj + mu * mu), I, I),
            (aa, a.R, b.R),
        ],
    )
    ring = Series((1, 1, 2))
    ops = [(G, D, H)[j][RING.lookup[(x, y)]] for x, y, j in ring.idx]
    X = np.zeros((ring.n, a.n * b.n), complex)
    X[0, 0] = 1.0
    Y = _jet_action(ops, ring, X, dt)
    return Jet.pack(
        [2 * Y[ring.lookup[(x, y, 2)]].real.reshape(sh, order="F") for x, y in RING.idx]
    )


def discrete_variance_jet(
    pricer,
    c,
    V,
    d,
    e,
    mixed=None,
    accumulator_nodes=32,
    return_nodes=100,
    return_extent=1.5,
    cache=None,
):
    E = pricer.engine
    P = pricer.params
    cache = {} if cache is None else cache
    key = ("discrete_variance_moment", tuple(c.monitoring))
    M = QMomentJet(E, parameters(P, d, e, mixed))
    G, *_ = M.operators(0.0)
    sh = G[0].shape
    if key not in cache:
        H = Jet(np.zeros(sh))
        for dt in reversed(np.diff(c.monitoring)):
            dt = float(dt)
            k = ("squared_return_jet", dt)
            if k not in cache:
                cache[k] = squared_return_jet(M, dt)
            H = M.action(G, H, dt) + cache[k]
        cache[key] = H
    fair = (c.accrued + M.eval(cache[key], V)) / c.denominator
    df = c.notional * np.exp(-P.r * c.maturity)
    parity = df * (fair - c.strike)
    if c.kind == "swap":
        return parity
    cap = c.strike * c.denominator
    if cap <= c.accrued:
        return parity if c.kind == "call" else Jet(np.zeros(len(V.v)))
    if accumulator_nodes < 3 or return_nodes < 8 or return_extent <= 0:
        raise ValueError("Invalid variance option controls")
    if "discrete_variance_real" not in cache:
        F = DirectReturnFilter(
            E,
            log_modes=pricer.settings.get("log_modes", 20),
            log_scale=pricer.settings.get("log_scale", 6.0),
            jump_nodes=pricer.settings.get("jump_nodes", 48),
            measure="Q",
        )
        cache["discrete_variance_real"] = (F, RealJet(F.generator, d, e, mixed))
    F, R = cache["discrete_variance_real"]
    grid = np.linspace(0, cap, accumulator_nodes)
    n = E.n**2
    W = variance_insertion_weights(F.log, grid, return_nodes)
    Y = np.zeros((len(grid), n))
    Y[:, 0] = (cap - grid) / c.denominator
    Y = Jet(Y)
    for t in reversed(np.diff(c.monitoring)):
        k = ("discrete_variance_kernel", float(t))
        if k not in cache:
            cache[k] = R.kernel(float(t))
        K = cache[k]
        Y = Jet.pack(
            [
                sum(
                    np.einsum("ajk,ikb,jb->ai", W, K.a[i], Y.a[j], optimize=True)
                    for i, j in ps
                )
                for ps in RING.pairs
            ]
        )
    y = Jet.pack(
        [
            np.array([np.interp(c.accrued, grid, z[:, i]) for i in range(n)]).reshape(
                sh, order="F"
            )
            for z in Y.a
        ]
    )
    put = df * M.eval(y, V)
    return put + parity if c.kind == "call" else put


def discrete_variance_second(
    pricer, c, S, v, direction_x, direction_y=None, **settings
):
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,):
        raise ValueError("19 natural directions required")
    out = discrete_variance_jet(
        pricer, c, Jet(np.asarray([v], float)), d, e, **settings
    )[0]
    return SecondSensitivity(
        float(out.v),
        float(out.a[2]),
        float(out.a[1]),
        float(out.a[3]),
        "discrete_variance_matched",
    )
