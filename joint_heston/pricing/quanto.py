"""Fixed-conversion quanto European via direct Laguerre foreign-to-domestic tilt."""

import numpy as np

from ..direct import Tensor3
from ..model import Arguments
from ..spectral import Tensor
from .realspace import EventSolver


class QuantoSolver(EventSolver):
    def __init__(self, E, fx, **settings):
        super().__init__(E, **settings)
        P = E.params
        fx.validate(P)
        a, b = E.bases
        I, J, K = np.eye(a.n), np.eye(b.n), np.eye(self.log.dim)
        c = -fx.volatility * np.asarray(fx.correlations)
        sig = P.arr("sigma")
        self.shift = c
        self.generator.discount = fx.domestic_rate
        G = self.generator.G
        self.generator.G = Tensor3(
            G.shape,
            G.terms
            + [
                (c[0], (a.R, J, self.log.D1)),
                (c[2], (I, b.R, self.log.D1)),
                (c[1] * sig[0], (a.P, J, K)),
                (c[3] * sig[1], (I, b.P, K)),
            ],
        )
        self.shift_vec = c[0] * np.outer(a.R[:, 0], J[:, 0]) + c[2] * np.outer(
            I[:, 0], b.R[:, 0]
        )

    def source(self, left, right):
        f = super().source(left, right)
        x, w, L = self.quadrature()
        der = (
            (right - left)
            * np.exp(-0.5 * (x / self.width) ** 2)
            / (self.width * np.sqrt(2 * np.pi))
        )
        return f + self.shift_vec[:, :, None] * (L @ (w * der))


def quanto_price(pricer, c, S, v):
    E = pricer.engine
    P = E.params
    o = c.option
    fx = c.fx
    fx.validate(P)
    T = o.maturity
    K = o.strike
    if T == 0:
        return fx.conversion * max((S - K) * (1 if o.kind == "call" else -1), 0.0)
    if fx.volatility == 0 or not any(fx.correlations):
        return float(
            fx.conversion
            * np.exp(-(fx.domestic_rate - P.r) * T)
            * pricer.price(o, S, v)
        )
    s = QuantoSolver(E, fx, **pricer.settings)
    st = s.propagate(s.terminal(lambda x: -np.expm1(np.minimum(x, 0.0)), 1.0, 0.0), T)
    put = K * s.value(st, np.log(S / K), v)
    if o.kind == "put":
        return fx.conversion * put
    A = Arguments(z=1, omega=1)
    E._check(A, T, v)
    G = E.operators(A)[1][0]
    a, b = E.bases
    I, J = np.eye(a.n), np.eye(b.n)
    c0, c1, c2, c3 = s.shift
    sig = P.arr("sigma")
    H = Tensor(
        G.shape,
        G.terms
        + [(c0, a.R, J), (c2, I, b.R), (c1 * sig[0], a.P, J), (c3 * sig[1], I, b.P)],
    )
    l1, l2 = E.evaluation(v)
    mean = S * (l1 @ H.propagate(E.initial((0, 0)), T) @ l2).real
    return float(fx.conversion * (put + np.exp(-fx.domestic_rate * T) * (mean - K)))
