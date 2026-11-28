"""Shared second-order real-space generator, terminal-value and kernel jets.
Taylor components (base, y, x, xy) in natural or composed chart directions.
The actual finite Gaussian translation rule and moving Laguerre basis are
 differentiated, including moving evaluation points of measurement quadrature.
"""

import numpy as np
from scipy.special import ndtr

from ..numerics.taylor import taylor_action
from .direct_second import jump_jet, propagate, tensor3
from .second_order import RING, BasisJet, Jet, diag, outer, parameters


class RealJet:
    def __init__(self, g, d, e, mixed=None, parameter_jet=None, bases=None):
        if g.return_weight != 1:
            raise NotImplementedError(
                "Weighted return jets require separate contract calculus"
            )
        P = g.engine.params
        self.g = g
        self.p = parameters(P, d, e, mixed) if parameter_jet is None else parameter_jet
        kp, k, s, rho, kq, aa, bb, c12, c21, lp, lq, sj, mu, m, sig, _pi, *_ = self.p
        n1, n2 = g.engine.variance_shape
        log = g.log
        I, J, K = np.eye(n1), np.eye(n2), np.eye(log.dim)
        D, H = log.D1, log.D2
        stock = int(g.stock)
        q = g.measure == "Q"
        self.a, self.b = a, b = bases or [
            BasisJet(k[i], s[i], g.engine.variance_shape[i]) for i in range(2)
        ]
        eta = rho * sig
        chi = lq * ((mu + sj * sj / 2).exp() - 1)
        self.drift = drift = P.r - P.q - chi if q else m
        lam = lq if q else lp
        mu = mu if q else Jet(0.0)
        if stock:
            lam = lam * (mu + sj * sj / 2).exp()
            mu = mu + sj * sj
        self.lam, self.mu, self.sj = lam, mu, sj
        base = [
            -diag(np.arange(B.n)) * kp[i] + ((kp[i] - kq[i]) * B.T if q else 0)
            for i, B in enumerate((a, b))
        ]
        va = s[0] * a.J
        vb = s[1] * b.J
        Hd = H + (-1 + 2 * stock) * D
        Hc = Hd if q else H
        W = D + stock * K
        terms = [
            (1, (base[0], J, K)),
            (1, (I, base[1], K)),
            (bb * sig[0] * sig[1], (a.P, b.P, K)),
            (drift, (I, J, D)),
            (lam, (I, J, jump_jet(log, mu, sj, g.jump_nodes) - K)),
            (0.5, (va, J, Hd)),
            (0.5, (I, vb, Hd)),
            (aa, (a.R, b.R, Hc)),
            (eta[0], (a.T, J, W)),
            (eta[1], (I, b.T, W)),
            (c21 * sig[0], (a.P, b.R, W)),
            (c12 * sig[1], (a.R, b.P, W)),
        ]
        self.ops = tensor3(g.shape, terms)
        self.var = (
            outer(va[:, 0], J[:, 0])
            + outer(I[:, 0], vb[:, 0])
            + 2 * aa * outer(a.R[:, 0], b.R[:, 0])
        )
        self.one = np.outer(I[:, 0], J[:, 0])

    def source(self, s, left, right):
        x, w, L = s.quadrature()
        width = s.width
        stock = int(self.g.stock)
        d1 = (
            (right - left)
            * np.exp(-0.5 * (x / width) ** 2)
            / (width * np.sqrt(2 * np.pi))
        )
        d2 = -x / width**2 * d1
        z = (x + self.mu) / (width**2 + self.sj * self.sj).sqrt()
        pdf = lambda v: np.exp(-0.5 * v * v) / np.sqrt(2 * np.pi)
        jump = (right - left) * (
            z.fun(ndtr, pdf, lambda v: -v * pdf(v)) - ndtr(x / width)
        )
        cash = L @ (w * (self.drift * d1 + self.lam * jump))
        diff = L @ (w * (d2 + (-1 + 2 * stock) * d1))
        return self.one[:, :, None] * cash + 0.5 * self.var[:, :, None] * diff

    def _evolve(self, initial, t, adjoint=False, sources=None):
        values = self.g.contour_components(
            initial, t, ops=self.ops, pairs=RING.pairs, adjoint=adjoint, sources=sources
        )
        if values is not None:
            return values
        if sources is not None:
            # An affine terminal-value jet is a single RHS.
            sh = self.g.shape
            seed = Jet.pack([a.reshape(sh, order="F") for a in initial])
            result = propagate(self.ops, [f.ravel() for f in sources], seed, t)
            return np.stack([y.ravel(order="F")[:, None] for y in result.a])

        def block(i, dense):
            op = self.ops[i].dense() if dense else self.ops[i].linear()
            return op.T if adjoint else op

        return taylor_action(
            RING.pairs,
            initial,
            t,
            [bool(op.groups) for op in self.ops],
            block,
            self.ops[0].trace,
        )

    def _kernel_columns(self, X, t):
        initial = np.zeros((RING.n, *X.shape))
        initial[0] = X
        return self._evolve(initial, t)

    def kernel(self, t):
        n = self.g.engine.variance_size
        X = np.kron(self.g.log.values(0.0)[:, None], np.eye(n))
        return Jet.pack(
            [
                y.reshape(n, self.g.log.dim, n, order="F")
                for y in self._kernel_columns(X, t)
            ]
        )

    def observations(self, filter, returns, durations):
        matrices = filter._component_observation_plan(
            returns, durations, RING.n, self._kernel_columns, lambda t: self.kernel(t).a
        )
        for i in range(len(returns)):
            result = matrices(i)
            yield None if result is None else Jet.pack(result)

    def observation_action(self, r, t, posterior):
        n = self.g.engine.variance_size
        log = self.g.log
        X = np.stack([np.kron(log.values(-r), p).reshape(-1, 1) for p in posterior.a])
        Y = self._evolve(X, t, adjoint=True)
        return Jet.pack([log.values(0.0) @ y.reshape(log.dim, n) for y in Y])

    def european_coefficients(self, s, o, fun, left, right):
        F = self.source(s, left, right)
        terminal = s.terminal(fun, left, right).coefficients
        initial = np.zeros((4, terminal.size, 1))
        initial[0, :, 0] = terminal.ravel(order="F")
        sources = np.stack([a.ravel(order="F")[:, None] for a in F.a])
        Y = self._evolve(initial, o.maturity, sources=sources)
        return Jet.pack([a.reshape(terminal.shape, order="F") for a in Y])

    def evaluate(self, Y, s, x, V, left, right):
        # Vectorized conditional values; evaluation states may also be jets.
        a = self.a.values(V[:, 0])
        b = self.b.values(V[:, 1])
        L = s.log.values(x)
        coefficients = Jet.pack([c @ L for c in Y.a])
        return (a * (coefficients @ b)).sum(axis=0) + s.anchor(x, left, right)


def batch_action(ops, X, t):
    initial = np.zeros((RING.n, *X.shape), dtype=X.dtype)
    initial[0] = X
    return Jet.pack(
        taylor_action(
            RING.pairs,
            initial,
            t,
            [bool(op.groups) for op in ops],
            lambda i, dense: ops[i].dense() if dense else ops[i].linear(),
            ops[0].trace,
        )
    )
