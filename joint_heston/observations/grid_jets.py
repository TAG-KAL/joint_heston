"""Matched analytical likelihood derivatives of positive real-space grid filters.
Fixed physical grid, fixed integration scheme, fixed Poisson count support in
an open neighborhood, and piecewise linear interpolation. No finite parameter
perturbation. Reject interpolation/cutoff kinks rather than fabricate Hessians.
"""

import numpy as np
from scipy.special import gammaln, ndtr, roots_hermitenorm
from scipy.stats import poisson

from ..differentiation.second_order import Jet, mat, parameters, solve, stack
from .cell_jets import CellLikelihoodJet
from .guarded_grid import FilterAccuracyError, GuardedGridFilter


class FixedGridJet:
    def __init__(self, F, d, e=None, mixed=None, kink_tolerance=1e-10):
        if not F.fixed_nodes:
            raise ValueError(
                "Provide fixed physical variance_nodes for analytical grid derivatives"
            )
        d = np.asarray(d, float)
        e = d if e is None else np.asarray(e, float)
        if (
            d.shape != (19,)
            or e.shape != (19,)
            or not np.isfinite([d, e]).all()
            or kink_tolerance < 0
        ):
            raise ValueError("Invalid grid-jet directions")
        self.F = F
        self.p = parameters(F.engine.params, d, e, mixed)
        self.kink = kink_tolerance
        self.cache = {}
        self.states = Jet(F.states)
        self.margin = np.inf
        self.diff = 0.0

    def _weights(self, z, g):
        v = z.v
        dist = np.min(abs(v[:, None] - g[None, :]), axis=1)
        self.margin = min(self.margin, float(dist.min()))
        moving = np.maximum.reduce([abs(x) for x in z.a[1:]]) > 1e-12
        if np.any((dist <= self.kink * np.maximum(1, abs(v))) & moving):
            raise FilterAccuracyError(
                "Variance interpolation kink: analytic grid derivative unverified"
            )
        active = (v > g[0]) & (v < g[-1])
        v = np.clip(v, g[0], g[-1])
        j = np.minimum(np.searchsorted(g, v, side="right") - 1, len(g) - 2)
        Z = Jet(v, *(x * active for x in z.a[1:]))
        a = (Z - g[j]) / (g[j + 1] - g[j])
        out = []
        for i, t in enumerate(a.a):
            A = np.zeros((len(v), len(g)))
            A[np.arange(len(v)), j + 1] = t
            A[np.arange(len(v)), j] = 1 - t if i == 0 else -t
            out.append(A)
        return Jet.pack(out)

    def _step(self, t):
        F = self.F
        P = F.engine.params
        kp, k, s, rho, kq, aa, bb, c12, c21, lp, lq, sj, mu, m, sig, *_ = self.p
        Q = F.measure == "Q"
        lam = lq if Q else lp
        mu = mu if Q else Jet(0.0)
        kap = kq if Q else kp
        beta = kp * s * k
        scheme = getattr(F, "scheme", "euler")
        g, w = roots_hermitenorm(F.shock_nodes)
        w /= np.sqrt(2 * np.pi)
        xy = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
        weights = np.outer(w, w).ravel()
        chol = mat([[1, 0], [bb, (1 - bb * bb).sqrt()]])
        dB = xy @ chol.T * np.sqrt(t)
        cvv = mat([[1, bb], [bb, 1]])
        cwv = mat([[rho[0], c12], [c21, rho[1]]])
        reg = solve(cvv, cwv.T).T
        res = mat([[1, aa], [aa, 1]]) - reg @ cwv.T
        grid = F.grid
        h = grid[1] - grid[0]
        edges = np.r_[grid - h / 2, grid[-1] + h / 2]
        lt = lam * t
        nmax = int(poisson.isf(F.jump_tail, lt.v))
        counts = np.arange(nmax + 1)
        if any(np.any(x) for x in lt.a[1:]):
            tail = poisson.sf(nmax, lt.v)
            prev = poisson.sf(nmax - 1, lt.v)
            if (
                min(abs(tail - F.jump_tail), abs(prev - F.jump_tail))
                <= F.jump_tail * 1e-8
            ):
                raise FilterAccuracyError("Poisson count truncation kink")
        prob = (-lt + counts * lt.log() - gammaln(counts + 1)).exp()
        rows = []
        pdf = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)
        for v in F.states:
            u = np.sqrt(v)
            dx = (
                P.r
                - P.q
                - lq * ((mu + sj * sj / 2).exp() - 1)
                - 0.5 * v.sum()
                - aa * u.prod()
                if Q
                else m - 0.5 * v.sum()
            )
            var = (u @ res @ u) * t
            vn = v + (beta - kap * v) * t + sig * u * dB
            if scheme == "implicit_sqrt":
                A = 1 + kap * t / 2
                C = (beta / 2 - sig * sig / 8) * t
                y = u + sig * dB / 2
                root = (y * y + 4 * A * C).sqrt()
                pos = (
                    y.v >= 0
                )  # avoid cancellation in the negative branch, evaluate selectively
                safe = Jet.pack(
                    [
                        np.where(pos, 1.0 if i == 0 else 0.0, z)
                        for i, z in enumerate((root - y).a)
                    ]
                )
                left = (y + root) / (2 * A)
                right = 2 * C / safe
                uu = Jet.pack([np.where(pos, a, b) for a, b in zip(left.a, right.a)])
                vn = uu * uu
            mean = dx * t + (dB @ reg.T) @ u
            sd = (var + counts * sj * sj).sqrt()
            arg = (edges[:, None, None] - mean[None, :, None] - counts * mu) / sd
            cdf = arg.fun(ndtr, pdf, lambda x: -x * pdf(x))
            density = (
                Jet.pack([np.diff(a, axis=0) for a in cdf.a]) @ prob
            )  # (return,shock)
            a = self._weights(vn[:, 0], F.nodes[0])
            b = self._weights(vn[:, 1], F.nodes[1])
            dest = Jet.pack(
                [
                    x.reshape(len(weights), F.n)
                    for x in (b[:, :, None] * a[:, None, :]).a
                ]
            )
            rows.append((density * weights) @ dest)
        return stack(rows, axis=1)

    def kernel(self, tau):
        if tau not in self.cache:
            F = self.F
            A = self._step(tau / F.substeps)
            K = A
            n = len(F.grid)
            mid = n // 2
            for _ in range(1, F.substeps):
                Y = [np.zeros_like(K.v) for i in range(4)]
                for k in range(n):
                    shift = k - mid
                    lo = max(0, -shift)
                    hi = min(n, n - shift)
                    if lo < hi:
                        z = K[k] @ A[lo:hi]
                        for j, x in enumerate(z.a):
                            Y[j][lo + shift : hi + shift] += x
                K = Jet.pack(Y)
            h = F.grid[1] - F.grid[0]
            K = K / K.sum(axis=(0, 2))[None, :, None] / h
            actual = F.kernel(tau)[0]
            delta = float(np.max(abs(K.v - actual)))
            self.diff = max(self.diff, delta)
            if not np.allclose(K.v, actual, rtol=1e-8, atol=1e-9):
                raise ArithmeticError("Positive-grid jet does not match actual kernel")
            self.cache[tau] = Jet(actual, *K.a[1:])
        return self.cache[tau]

    def stationary(self, tau):
        T = self.kernel(tau).sum(axis=0) * (self.F.grid[1] - self.F.grid[0])
        n = self.F.n
        A = T.T - np.eye(n)
        a = [x.copy() for x in A.a]
        a[0][-1] = 1.0
        for x in a[1:]:
            x[-1] = 0.0
        rhs = np.zeros(n)
        rhs[-1] = 1.0
        p = solve(Jet.pack(a), rhs)
        if np.min(p.v) < -1e-10 or not np.allclose(
            p.v, self.F.stationary(tau), atol=1e-8
        ):
            raise FilterAccuracyError(
                "Grid stationary prior not a matched interior solution"
            )
        return p

    def observation(self, r, t):
        F = self.F
        K = self.kernel(t)
        if isinstance(F, GuardedGridFilter):
            return sum(w * K[j] for j, w in F._return_weights(r))
        h = F.grid[1] - F.grid[0]
        j = int(np.clip(np.floor((r - F.grid[0]) / h + 0.5), 0, len(F.grid) - 1))
        return K[j]

    def run(self, returns, durations, p0, quote_jets=None):
        F = self.F
        p = p0 if isinstance(p0, Jet) else Jet(p0)
        dt = np.broadcast_to(durations, np.shape(returns))
        q = quote_jets or {}
        callbacks = {i: (lambda V, cb=cb: cb(self.states).v) for i, cb in q.items()}
        ref = F.run(returns, dt, p.v, callbacks)
        ev = []
        for i, (r, t) in enumerate(zip(returns, dt)):
            A = self.observation(r, float(t))
            shift = 0.0
            if i in q:
                ll = q[i](self.states)
                shift = float(ll.v.max())
                A = A * (ll - shift).exp()[None, :]
            p = A.T @ p
            z = p.sum()
            ev.append(z.log() + shift)
            p = p / z
        evidence = stack(ev)
        diff = max(
            self.diff,
            float(np.max(abs(ref.log_evidence - evidence.v))),
            float(np.max(abs(ref.filtered[-1] - p.v))),
        )
        if diff > 1e-8:
            raise ArithmeticError(
                "Grid likelihood jet not matched to actual finite filter"
            )
        return CellLikelihoodJet(
            evidence.sum(), evidence, p, self.states, self.margin, diff
        )
