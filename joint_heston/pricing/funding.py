"""Finite-horizon expected monetary funding for compatible linear perpetuals."""

import numpy as np
from scipy.special import roots_legendre

from ..model import Arguments, state


def expected_funding(engine, contract, S, v, tau, measure="P", nodes=12):
    if measure not in ("P", "Q") or tau < 0 or nodes < 1 or S <= 0:
        raise ValueError("Invalid funding inputs")
    v = state(v)
    P = engine.params
    f = contract.funding_coefficients(P)
    z0, *p = contract.basis
    a, b = engine.bases
    # Exact continuum terminal multiplication projections (not R @ projected exp).
    u = [a.project(p[0], d) for d in (0, 1, 0.5)]
    w = [b.project(p[1], d) for d in (0, 1, 0.5)]
    X = (
        f[0] * np.outer(u[0], w[0])
        + f[1] * np.outer(u[1], w[0])
        + f[2] * np.outer(u[0], w[1])
        + f[3] * np.outer(u[2], w[2])
    )
    arg = Arguments(z=1, p=tuple(p), omega=int(measure == "Q"))
    # A positive terminal-loading margin dominates linear funding weights.
    engine._check(Arguments(z=1, p=tuple(t + 1e-3 for t in p), omega=arg.omega), tau, v)
    G = engine.operators(arg)[1][0]
    l1, l2 = engine.evaluation(v)
    x, wq = roots_legendre(nodes)
    return float(
        (
            S
            * np.exp(z0)
            * contract.multiplier
            * sum(
                q * (l1 @ G.propagate(X, t) @ l2)
                for t, q in zip(tau * (x + 1) / 2, tau * wq / 2)
            )
        ).real
    )
