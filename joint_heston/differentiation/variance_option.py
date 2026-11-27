"""Matched analytical structural jets for the continuous variance-option solver.
Exact Gaussian-square hat insertion avoids mark quadrature kinks. Accrued
continuous variation uses the same finite upwind operator as valuation.
"""

import numpy as np

from ..direct import Tensor3
from ..pricing.variance_jump import gaussian_square_jet
from .direct_second import tensor3
from .real_jets import batch_action
from .second_order import Jet, SecondSensitivity, parameters
from .variance_jets import QMomentJet


def variance_option_jet(
    pricer, c, V, d, e, mixed=None, accumulator_nodes=64, cache=None
):
    if accumulator_nodes < 3:
        raise ValueError("At least three accumulator nodes")
    E = pricer.engine
    P = E.params
    T = c.maturity
    cap = c.strike * c.denominator
    cache = {} if cache is None else cache
    if "variance_moment_jet" not in cache:
        cache["variance_moment_jet"] = QMomentJet(E, parameters(P, d, e, mixed))
    M = cache["variance_moment_jet"]
    _kp, _k, s, _rho, _kq, aa, _bb, _c12, _c21, _lp, lq, sj, mu, *_ = M.p
    df = c.notional * np.exp(-P.r * T)
    mean = c.accrued + T * M.variance_strike(T, V)
    parity = (
        df * (mean / c.denominator - c.strike)
        if c.kind == "call"
        else Jet(np.zeros(len(V.v)))
    )
    if cap <= c.accrued:
        return parity
    key = ("variance_option", T, cap, c.denominator, c.accrued, accumulator_nodes)
    if key not in cache:
        a, b = M.a, M.b
        I = np.eye(E.n)
        grid = np.linspace(0, cap, accumulator_nodes)
        D = np.zeros((len(grid),) * 2)
        j = np.arange(len(grid) - 1)
        D[j, j] = -1 / grid[1]
        D[j, j + 1] = 1 / grid[1]
        K = np.eye(len(grid))
        Q = gaussian_square_jet(grid, mu, sj)
        G = M.operators(0.0)[0]
        shape = (E.n, E.n, len(grid))
        extra = tensor3(
            shape,
            [
                (1, (s[0] * a.J, I, D)),
                (1, (I, s[1] * b.J, D)),
                (2 * aa, (a.R, b.R, D)),
                (lq, (I, I, Q - K)),
            ],
        )
        ops = [
            Tensor3(
                shape,
                [(q.real, (U, VV, K)) for q, U, VV in G[i].terms] + extra[i].terms,
            )
            for i in range(4)
        ]
        X = np.zeros(shape)
        X[0, 0] = (cap - grid) / c.denominator
        Y = batch_action(ops, X.ravel(order="F")[:, None], T)
        Y = Jet.pack([y.reshape(shape, order="F") for y in Y.a])
        j = min(np.searchsorted(grid, c.accrued, side="right") - 1, len(grid) - 2)
        f = (c.accrued - grid[j]) / (grid[j + 1] - grid[j])
        cache[key] = (1 - f) * Y[:, :, j] + f * Y[:, :, j + 1]
    return df * M.eval(cache[key], V) + parity


def variance_option_second(
    pricer,
    c,
    S,
    v,
    direction_x,
    direction_y=None,
    accumulator_nodes=64,
    variance_jump_method="analytic",
    jump_nodes=None,
):
    if variance_jump_method != "analytic":
        raise ValueError(
            "Analytical variance-option derivatives require the analytical jump insertion"
        )
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    r = variance_option_jet(
        pricer,
        c,
        Jet(np.asarray([v], float)),
        d,
        e,
        accumulator_nodes=accumulator_nodes,
    )[0]
    return SecondSensitivity(
        float(r.v),
        float(r.a[2]),
        float(r.a[1]),
        float(r.a[3]),
        "analytic_square_variance_option",
    )
