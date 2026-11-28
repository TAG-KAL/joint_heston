"""Analytic second-order European pricing in the direct Laguerre solver.
Gaussian jump translation includes the distributional derivative of the
piecewise-smooth trial basis at zero. No Fourier or finite differences.
"""

from dataclasses import replace

import numpy as np

from ..contracts import Option
from ..direct import Tensor3
from ..numerics.taylor import taylor_action
from .second_order import (
    RING,
    Jet,
    SecondSensitivity,
    asjet,
)


def translation_second(log, y):
    # f'' = classical half-line derivative + jump(f') delta_0.
    n = log.n
    s = np.sqrt(log.scale)
    jump = log.raw_derivative(np.r_[np.full(n, s), np.full(n, -s)], transpose=True)
    second = log.raw_derivative(log.raw_derivative(log.T))
    return log.T.T @ log.raw_translate(y) @ second + np.outer(
        log.values(-y), jump @ log.T
    )


def jump_jet(log, mu, sig, nodes):
    if hasattr(log, "lo"):
        # Direct killed-domain Gaussian density quadrature. Jumps outside domain
        # are killed exactly as in DirichletLogBasis.gaussian_jump.
        dx = log.x[None, :] - log.x[:, None] - mu
        K = (-0.5 * (dx / sig) ** 2).exp() / (np.sqrt(2 * np.pi) * sig)
        B = log.B * log.w
        return B @ K @ B.T
    value, D, Dz, D2, D2z, D2zz = log.gaussian_moments(float(mu.v), float(sig.v), nodes)
    _, my, mx, mxy = mu.a
    _, sy, sx, sxy = sig.a
    return Jet(
        value,
        D * my + Dz * sy,
        D * mx + Dz * sx,
        D * mxy + Dz * sxy + D2 * mx * my + D2z * (mx * sy + sx * my) + D2zz * sx * sy,
    )


def tensor3(shape, terms):
    result = [[] for _ in range(4)]
    for q, ABC in terms:
        q = asjet(q)
        A, B, C = map(asjet, ABC)
        for k, pairs in enumerate(RING.pairs):
            for i, j in pairs:
                for l, m in RING.pairs[j]:
                    for a, b in RING.pairs[m]:
                        if (
                            q.a[i] != 0
                            and np.any(A.a[l])
                            and np.any(B.a[a])
                            and np.any(C.a[b])
                        ):
                            result[k].append((float(q.a[i]), (A.a[l], B.a[a], C.a[b])))
    return [Tensor3(shape, r) for r in result]


def propagate(ops, source, initial, t):
    N = ops[0].size
    sh = ops[0].shape

    X = np.zeros((4, N + 1))
    X[:, :N] = [a.ravel(order="F") for a in asjet(initial).a]
    X[0, N] = 1.0
    Y = taylor_action(
        RING.pairs,
        X,
        t,
        [bool(op.groups) or np.any(f) for op, f in zip(ops, source)],
        lambda i, dense: ops[i].affine_operator(source[i], dense),
        ops[0].trace,
    )
    return Jet.pack([x[:N].reshape(sh, order="F") for x in Y])


def direct_second(pricer, o, S, v, direction_x, direction_y=None):
    if not isinstance(o, Option) or o.exercise or pricer._compressors:
        raise ValueError("Unreduced European only")
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,) or not np.isfinite([d, e]).all():
        raise ValueError("Expected natural coordinate directions")
    if pricer._parity(o):
        # Parity offset S exp(-qT) - K exp(-rT) is constant in these coordinates.
        put = direct_second(pricer, replace(o, kind="put"), S, v, d, e)
        return replace(put, value=put.value + pricer.parity_offset(o, S))
    stock, fun, left, right = pricer._payoff(o)
    s0 = pricer.solver(stock)
    if o.maturity == 0:
        return SecondSensitivity(pricer.price(o, S, v), 0.0, 0.0, 0.0, "direct")
    from .real_jets import RealJet

    jet = RealJet(s0.generator, d, e)
    coeff = jet.european_coefficients(s0, o, fun, left, right)
    x = np.log(S / o.strike)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
    out = (
        scale
        * np.exp(-s0.generator.discount * o.maturity)
        * jet.evaluate(coeff, s0, x, Jet(np.asarray(v)[None, :]), left, right)[0]
    )
    return SecondSensitivity(
        float(out.a[0]), float(out.a[2]), float(out.a[1]), float(out.a[3]), "direct"
    )
