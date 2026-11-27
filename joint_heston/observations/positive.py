"""Positive finite-state observation kernel derived from direct Laguerre propagation.
Projection is deliberately changed: negative density entries are removed and rows
renormalized over a finite return grid. Diagnostics quantify that modification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, roots_genlaguerre

from .direct_filter import DirectReturnFilter


@dataclass(frozen=True)
class KernelDiagnostics:
    maximum_negative_mass: float
    maximum_raw_mass_error: float
    maximum_repair_l1: float
    return_extent: float
    grid_points: int


@dataclass(frozen=True)
class PositiveHistory:
    log_likelihood: float
    filtered: np.ndarray
    smoothed: np.ndarray
    filtered_means: np.ndarray
    smoothed_means: np.ndarray
    filtered_covariances: np.ndarray
    smoothed_covariances: np.ndarray
    states: np.ndarray
    diagnostics: tuple
    log_evidence: np.ndarray
    status: str = "POSITIVE_REPAIRED_FINITE_KERNEL"


class PositiveReturnFilter:
    def __init__(
        self,
        engine,
        log_modes=24,
        log_scale=10.0,
        jump_nodes=48,
        return_extent=1.2,
        return_points=301,
        max_repair=0.25,
        max_entries=5_000_000,
        measure="P",
    ):
        if return_extent <= 0 or return_points < 9 or max_repair < 0:
            raise ValueError("Invalid positive kernel controls")
        self.engine = engine
        self.direct = DirectReturnFilter(
            engine, log_modes, log_scale, jump_nodes, max_entries, measure
        )
        self.grid = np.linspace(-return_extent, return_extent, return_points)
        self.max_repair = max_repair
        self.cache = {}
        nodes = []
        weights = []
        L = []
        for b in engine.bases:
            x, w = roots_genlaguerre(b.n, b.k - 1)
            nodes.append(x * b.s)
            weights.append(w * np.exp(-gammaln(b.k)))
            L.append(b.values(nodes[-1]))
        self.nodes = tuple(nodes)
        a, b = np.meshgrid(*nodes, indexing="ij")
        self.states = np.column_stack([a.ravel(order="F"), b.ravel(order="F")])
        self.L = np.kron(L[1], L[0])
        self.weights = np.kron(weights[1], weights[0])
        self.n = len(self.states)
        if return_points * self.n**2 > max_entries:
            raise ValueError("Positive kernel storage budget exceeded")

    def kernel(self, tau):
        if tau not in self.cache:
            # initial point evaluation, terminal quadrature integration
            raw = np.array(
                [
                    self.L.T
                    @ self.direct.observation(r, tau)
                    @ self.L
                    * self.weights[None, :]
                    for r in self.grid
                ]
            )
            w = np.full(len(self.grid), self.grid[1] - self.grid[0])
            w[[0, -1]] *= 0.5
            mass = np.einsum("r,rij->i", w, raw)
            negative = np.einsum("r,rij->i", w, np.maximum(-raw, 0.0))
            pos = np.maximum(raw, 0.0)
            total = mass + negative
            if np.any(total <= 0) or not np.isfinite(total).all():
                raise ValueError("No positive transition mass at one or more nodes")
            repaired = pos / total[None, :, None]
            change = np.einsum("r,rij->i", w, abs(repaired - raw))
            d = KernelDiagnostics(
                float(max(negative)),
                float(max(abs(mass - 1))),
                float(max(change)),
                float(self.grid[-1]),
                len(self.grid),
            )
            if d.maximum_repair_l1 > self.max_repair:
                raise ValueError(
                    f"Positive kernel repair exceeds tolerance: {d.maximum_repair_l1:.6g} > {self.max_repair:.6g}; refine spectral/return grid"
                )
            self.cache[tau] = (repaired, d, np.einsum("r,rij->ij", w, repaired))
        return self.cache[tau]

    def observation(self, r, tau):
        if not np.isfinite(r) or not self.grid[0] <= r <= self.grid[-1]:
            raise ValueError("Observed return outside finite positive-kernel support")
        K, _d, _ = self.kernel(tau)
        j = min(np.searchsorted(self.grid, r, side="right") - 1, len(self.grid) - 2)
        a = (r - self.grid[j]) / (self.grid[j + 1] - self.grid[j])
        return (1 - a) * K[j] + a * K[j + 1]

    def initial(self, v):
        # Positive interpolation onto the finite grid; outside node range is not silently clipped.
        from ..model import state

        v = state(v)
        ws = []
        for x, g in zip(v, self.nodes):
            if x < g[0] or x > g[-1]:
                raise ValueError("Initial variance outside positive quadrature grid")
            if len(g) == 1:
                w = np.ones(1)
            else:
                j = min(np.searchsorted(g, x, side="right") - 1, len(g) - 2)
                a = (x - g[j]) / (g[j + 1] - g[j])
                w = np.zeros(len(g))
                w[j : j + 2] = [1 - a, a]
            ws.append(w)
        return np.kron(ws[1], ws[0])

    def stationary(self, tau):
        T = self.kernel(tau)[2]
        a = np.vstack([T.T - np.eye(self.n), np.ones(self.n)])
        b = np.r_[np.zeros(self.n), 1.0]
        from scipy.optimize import lsq_linear

        p = lsq_linear(a, b, bounds=(0, np.inf)).x
        p /= p.sum()
        if np.linalg.norm(T.T @ p - p, 1) > 1e-7:
            raise ValueError("Positive stationary solve did not converge")
        return p

    def run(self, returns, durations, p0, quote_loglikelihood=None):
        r = np.asarray(returns, float)
        dt = np.broadcast_to(durations, r.shape)
        p = np.asarray(p0, float)
        if (
            r.ndim != 1
            or len(r) == 0
            or p.shape != (self.n,)
            or not np.isfinite(p).all()
            or min(p) < 0
            or not np.isclose(p.sum(), 1)
        ):
            raise ValueError("Normalized nonnegative grid probabilities required")
        hist = [p.copy()]
        ops = []
        zs = []
        ds = []
        ev = []
        ll = 0.0
        for i, (x, t) in enumerate(zip(r, dt)):
            A = self.observation(x, float(t))
            shift = 0.0
            if quote_loglikelihood and i in quote_loglikelihood:
                logq = np.asarray(quote_loglikelihood[i](self.states), float)
                if (
                    logq.shape != (self.n,)
                    or np.any(np.isnan(logq))
                    or not np.isfinite(logq.max())
                ):
                    raise ValueError("Invalid quote log likelihood")
                shift = float(logq.max())
                A = A * np.exp(logq - shift)[None, :]
            y = A.T @ p
            z = float(y.sum())
            if z <= 0 or not np.isfinite(z):
                raise ValueError("Zero observation evidence in repaired model")
            p = y / z
            hist.append(p.copy())
            ops.append(A)
            zs.append(z)
            ll += np.log(z) + shift
            ev.append(np.log(z) + shift)
            ds.append(self.kernel(float(t))[1])
        beta = np.ones(self.n)
        sm = [None] * len(hist)
        sm[-1] = hist[-1]
        for i in range(len(ops) - 1, -1, -1):
            beta = ops[i] @ beta / zs[i]
            q = hist[i] * beta
            sm[i] = q / q.sum()
        H = np.array(hist)
        U = np.array(sm)

        def stats(x):
            m = x @ self.states
            d = self.states[None, :, :] - m[:, None, :]
            return m, np.einsum("tn,tni,tnj->tij", x, d, d)

        fm, fc = stats(H)
        smn, sc = stats(U)
        return PositiveHistory(
            float(ll), H, U, fm, smn, fc, sc, self.states, tuple(ds), np.array(ev)
        )
