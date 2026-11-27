"""Continuous killed semigroup with Gaussian jump exits.
Laguerre variance factors retained; boundary-adapted orthogonal polynomials on
finite log interval. Single barriers use an explicit artificial remote boundary.
This is direct real-space Galerkin, not Fourier inversion or monitoring grids.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import eval_jacobi, roots_legendre

from ..model import state
from .realspace import RealGenerator


class DirichletLogBasis:
    def __init__(self, lo, hi, modes=24, nodes=128):
        if (
            not np.isfinite([lo, hi]).all()
            or lo >= hi
            or modes < 2
            or nodes < 2 * modes + 2
        ):
            raise ValueError("Invalid killed-domain basis controls")
        self.lo = lo
        self.hi = hi
        self.dim = modes
        self.nodes = nodes
        self.scale = (hi - lo) / 2
        self.center = (hi + lo) / 2
        y, w = roots_legendre(nodes)
        self.x = self.center + self.scale * y
        self.w = self.scale * w
        raw, der = self._raw(y)
        # Jacobi alpha=beta=2 orthogonal under (1-y^2)^2; normalized in dx.
        norm = np.sqrt(np.sum(raw**2 * self.w, axis=1))
        self.norm = norm
        B = raw / norm[:, None]
        D = der / norm[:, None] / self.scale
        self.B = B
        self.D1 = (B * self.w) @ D.T
        self.D2 = -(D * self.w) @ D.T

    def _raw(self, y):
        y = np.atleast_1d(y)
        j = np.arange(self.dim)[:, None]
        P = eval_jacobi(j, 2, 2, y)
        P1 = np.zeros_like(P)
        P1[1:] = (j[1:] + 5) / 2 * eval_jacobi(j[1:] - 1, 3, 3, y)
        return (1 - y * y) * P, -2 * y * P + (1 - y * y) * P1

    def values(self, x):
        if x <= self.lo or x >= self.hi:
            return np.zeros(self.dim)
        return self._raw((x - self.center) / self.scale)[0][:, 0] / self.norm

    def project(self, fun, breaks=()):
        edges = sorted(
            set([self.lo, self.hi] + [x for x in breaks if self.lo < x < self.hi])
        )
        q, w = roots_legendre(self.nodes)
        out = np.zeros(self.dim)
        for a, b in itertools.pairwise(edges):
            x = (a + b) / 2 + (b - a) * q / 2
            B = self._raw((x - self.center) / self.scale)[0] / self.norm[:, None]
            out += B @ (w * (b - a) / 2 * fun(x))
        return out

    def gaussian_jump(self, mu, sigma, nodes=None):
        # Backward convolution f(x+y) with f=0 outside absorbing interval.
        # Includes overshoots in the killed generator automatically.
        dx = self.x[None, :] - self.x[:, None] - mu
        K = np.exp(-0.5 * (dx / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        B = self.B * self.w
        return B @ K @ B.T


@dataclass(frozen=True)
class KilledResult:
    value: float
    log_domain: tuple
    artificial_boundary: bool
    modes: int
    notes: str = "Finite killed Galerkin semigroup; barrier continuously applied, jump overshoots killed; log-domain and cutoff convergence not certified."


class ContinuousBarrierPricer:
    def __init__(self, option_pricer, modes=24, nodes=160, remote_width=2.0):
        if remote_width <= 0:
            raise ValueError("Positive remote width required")
        self.options = option_pricer
        self.engine = option_pricer.engine
        self.modes = modes
        self.nodes = nodes
        self.remote_width = remote_width
        self._cache = {}

    def price(self, contract, S, v):
        from ..admissibility import boundary

        P = self.engine.params
        v = state(v)
        o = contract.option
        if not boundary(P) or P.premium != 0 and v.sum() == 0:
            raise ValueError("Q measure not certified")
        if S <= 0 or not np.isfinite(S):
            raise ValueError("Positive spot required")
        x = np.log(S / o.strike)
        lo = None if contract.lower is None else np.log(contract.lower / o.strike)
        hi = None if contract.upper is None else np.log(contract.upper / o.strike)
        hit = (lo is not None and x <= lo) or (hi is not None and x >= hi)
        artificial = lo is None or hi is None
        # Fixed remote log boundary independent of query state for strike caching.
        l = lo if lo is not None else min(0, hi) - self.remote_width
        h = hi if hi is not None else max(0, lo) + self.remote_width
        if not hit and not l < x < h:
            raise ValueError(
                "Current state outside artificial truncation; increase remote_width"
            )
        if hit:
            val = (
                self.options.price(o, S, v)
                if contract.knock == "in"
                else contract.rebate * np.exp(-P.r * o.maturity)
            )
            return KilledResult(float(val), (l, h), artificial, self.modes)
        if o.maturity == 0:
            val = self.options.price(o, S, v) if contract.knock == "out" else 0.0
            return KilledResult(float(val), (l, h), artificial, self.modes)
        stock, fun, _, _ = self.options._payoff(o)
        scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash

        def evaluate(stock, fun, key):
            key = (l, h, o.maturity, stock, key)
            if key not in self._cache:
                B = DirichletLogBasis(l, h, self.modes, self.nodes)
                G = RealGenerator(self.engine, B, stock=stock)
                X = G.one[:, :, None] * B.project(fun, (0.0,))
                Y = G.evolve(X, o.maturity) * np.exp(-G.discount * o.maturity)
                self._cache[key] = (B, Y)
            B, Y = self._cache[key]
            a, b = self.engine.evaluation(v)
            return float(np.einsum("i,j,k,ijk", a, b, B.values(x), Y))

        out = scale * evaluate(stock, fun, (o.kind, o.payoff))
        val = out
        if contract.knock == "in":
            val = self.options.price(o, S, v) - out
        elif contract.rebate:
            val += contract.rebate * (
                np.exp(-P.r * o.maturity)
                - evaluate(False, lambda x: np.ones_like(x), "survival")
            )
        return KilledResult(float(val), (l, h), artificial, self.modes)
