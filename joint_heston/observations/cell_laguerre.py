"""Positive-cell approximation built from the actual Laguerre return kernel.

Integrate over source/target gamma cells and return bins instead of evaluating
truncated polynomials at individual collocation points. Negative cell masses
are still possible; repair is measured, gated, and never a positivity theorem.
The finite-state approximation reconditions the within-cell state to the
reference gamma density after each transition. Distinct from the direct
moment filter and from an Euler transition kernel. No Fourier inversion.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import eval_genlaguerre, gammainc, gammaln, roots_legendre
from scipy.stats import gamma

from ..pricing.accumulator import log_values
from .direct_filter import DirectReturnFilter
from .guarded_grid import FilterAccuracyError
from .positive import PositiveHistory, PositiveReturnFilter


@dataclass(frozen=True)
class CellDiagnostics:
    maximum_negative_mass: float
    maximum_raw_mass_error: float
    maximum_repair_l1: float
    predictive_repair_l1: float
    conditioned_repair_l1: float
    raw_observation_evidence: float
    return_extent: float
    grid_points: int


def gamma_cell_integrals(base, edges):
    """Exact incomplete-gamma/Laguerre antiderivatives. Columns are cells.
    Edges in physical variance, include 0 and +infinity.
    """
    v = np.asarray(edges, float)
    if (
        v.ndim != 1
        or len(v) < 2
        or v[0] != 0
        or not np.isposinf(v[-1])
        or not np.isfinite(v[:-1]).all()
        or np.any(np.diff(v) <= 0)
    ):
        raise ValueError("Gamma cells must partition [0,infinity)")
    x = v / base.s
    k = base.k
    n = base.n
    F = np.zeros((n, len(x)))
    F[0] = gammainc(k, x)
    xx = x[1:-1]
    if n > 1 and len(xx):
        j = np.arange(1, n)
        coef = (
            (-1.0) ** j
            * np.exp(0.5 * (gammaln(j + 1) + gammaln(k) - gammaln(k + j)) - gammaln(k))
            / j
        )
        F[1:, 1:-1] = (
            coef[:, None]
            * eval_genlaguerre(j[:, None] - 1, k, xx[None, :])
            * np.exp(k * np.log(xx) - xx)[None, :]
        )
    out = np.diff(F, axis=1)
    if np.any(out[0] <= 0):
        raise ValueError("Cells have zero reference probability; reduce cell count")
    return out


class CellLaguerreFilter(PositiveReturnFilter):
    def __init__(
        self,
        engine,
        counts=(5, 5),
        log_modes=24,
        log_scale=12.0,
        jump_nodes=48,
        return_extent=0.8,
        return_points=201,
        bin_nodes=8,
        max_predictive_repair=0.05,
        max_conditioned_repair=0.05,
        max_entries=8_000_000,
        measure="P",
        cell_edges=None,
    ):
        if (
            len(counts) != 2
            or min(counts) < 2
            or return_points < 9
            or return_points % 2 != 1
            or return_extent <= 0
            or bin_nodes < 2
            or not 0 <= max_predictive_repair <= 2
            or not 0 <= max_conditioned_repair <= 2
        ):
            raise ValueError("Invalid cell-filter controls")
        self.engine = engine
        self.direct = DirectReturnFilter(
            engine, log_modes, log_scale, jump_nodes, max_entries, measure
        )
        self.grid = np.linspace(-return_extent, return_extent, return_points)
        self.h = self.grid[1] - self.grid[0]
        self.edges = np.r_[self.grid - self.h / 2, self.grid[-1] + self.h / 2]
        self.cache = {}
        self.raw = {}
        self.max_predictive_repair = max_predictive_repair
        self.max_conditioned_repair = max_conditioned_repair
        self.cell_edges = (
            tuple(
                np.r_[0.0, gamma.ppf(np.arange(1, n) / n, b.k, scale=b.s), np.inf]
                for n, b in zip(counts, engine.bases)
            )
            if cell_edges is None
            else tuple(np.array(g, float, copy=True) for g in cell_edges)
        )
        if len(self.cell_edges) != 2 or any(len(g) < 3 for g in self.cell_edges):
            raise ValueError("Two fixed physical cell partitions required")
        self.fixed_cells = cell_edges is not None
        I = [gamma_cell_integrals(b, g) for b, g in zip(engine.bases, self.cell_edges)]
        self.I = np.kron(I[1], I[0])
        self.weights = self.I[0]
        self.L = self.I / self.weights[None, :]
        self.n = len(self.weights)
        if return_points * self.n**2 > max_entries:
            raise ValueError("Cell kernel storage budget exceeded")
        means = []
        seconds = []
        for b, g, i in zip(engine.bases, self.cell_edges, I):
            z = g / b.s
            means.append(b.s * b.k * np.diff(gammainc(b.k + 1, z)) / i[0])
            seconds.append(
                b.s**2 * b.k * (b.k + 1) * np.diff(gammainc(b.k + 2, z)) / i[0]
            )
        aa, bb = np.meshgrid(*means, indexing="ij")
        self.states = np.column_stack([aa.ravel(order="F"), bb.ravel(order="F")])
        aa, bb = np.meshgrid(*seconds, indexing="ij")
        self.seconds = np.column_stack([aa.ravel(order="F"), bb.ravel(order="F")])
        self.nodes = tuple(means)
        g, w = roots_legendre(bin_nodes)
        J = []
        for lo, hi in zip(self.edges[:-1], self.edges[1:]):
            cuts = [lo, 0.0, hi] if lo < 0 < hi else [lo, hi]
            j = np.zeros(self.direct.log.dim)
            for a, b in itertools.pairwise(cuts):
                j += log_values(self.direct.log, -((a + b) / 2 + (b - a) * g / 2)) @ (
                    w * (b - a) / 2
                )
            J.append(j)
        self.bin_integrals = np.array(J)

    def kernel(self, tau):
        if tau not in self.cache:
            K = self.direct.kernel(tau)
            A = np.einsum("rk,ikj->rij", self.bin_integrals, K, optimize=True)
            raw = self.L.T @ A @ self.I
            mass = raw.sum(axis=(0, 2))
            neg = np.maximum(-raw, 0).sum(axis=(0, 2))
            positive = np.maximum(raw, 0.0)
            total = positive.sum(axis=(0, 2))
            if not np.isfinite(raw).all() or np.any(total <= 0):
                raise FilterAccuracyError("No usable spectral cell probability mass")
            rep = positive / total[None, :, None]
            change = abs(rep - raw).sum(axis=(0, 2))
            d = CellDiagnostics(
                float(neg.max()),
                float(max(abs(mass - 1))),
                float(change.max()),
                np.nan,
                np.nan,
                np.nan,
                float(self.grid[-1]),
                len(self.grid),
            )
            self.raw[tau] = raw
            self.cache[tau] = (rep / self.h, d, rep.sum(0))
        return self.cache[tau]

    def _index(self, r):
        if not np.isfinite(r) or not self.edges[0] <= r <= self.edges[-1]:
            raise FilterAccuracyError("Observed return outside finite cell bins")
        return min(np.searchsorted(self.edges, r, side="right") - 1, len(self.grid) - 1)

    def observation(self, r, tau):
        return self.kernel(tau)[0][self._index(r)]

    def initial(self, v):
        from ..model import state

        v = state(v)
        i, j = [
            min(np.searchsorted(g, x, side="right") - 1, len(g) - 2)
            for x, g in zip(v, self.cell_edges)
        ]
        p = np.zeros(self.n)
        p[i + len(self.nodes[0]) * j] = 1.0
        return p

    def run(self, returns, durations, p0, quote_loglikelihood=None):
        r = np.asarray(returns, float)
        dt = np.broadcast_to(durations, r.shape)
        p = np.asarray(p0, float)
        if (
            r.ndim != 1
            or not len(r)
            or p.shape != (self.n,)
            or not np.isfinite(p).all()
            or min(p) < 0
            or not np.isclose(p.sum(), 1)
        ):
            raise ValueError("Normalized cell prior required")
        hist = [p.copy()]
        ops = []
        zs = []
        ev = []
        ds = []
        for i, (x, t) in enumerate(zip(r, dt)):
            t = float(t)
            K, d, _T = self.kernel(t)
            raw = self.raw[t]
            j = self._index(x)
            A = K[j].copy()
            B = raw[j].copy() / self.h
            pred = float(p @ abs(K * self.h - raw).sum(axis=(0, 2)))
            shift = 0.0
            if quote_loglikelihood and i in quote_loglikelihood:
                ll = np.asarray(quote_loglikelihood[i](self.states), float)
                if (
                    ll.shape != (self.n,)
                    or np.isnan(ll).any()
                    or not np.isfinite(ll.max())
                ):
                    raise ValueError("Invalid cell quote likelihood")
                shift = float(ll.max())
                q = np.exp(ll - shift)
                A *= q[None, :]
                B *= q[None, :]
            z = float(np.sum(p @ A))
            zr = float(np.sum(p @ B))
            conditional = float(np.sum(p @ abs(A - B)) / z) if z > 0 else np.inf
            if (
                z <= 0
                or not np.isfinite(z)
                or zr <= 0
                or pred > self.max_predictive_repair
                or conditional > self.max_conditioned_repair
            ):
                raise FilterAccuracyError(
                    f"Observation {i}: cell repair budget exceeded (predictive {pred:.6g}, conditioned {conditional:.6g}, raw evidence {zr:.6g})"
                )
            p = A.T @ p / z
            hist.append(p.copy())
            ops.append(A)
            zs.append(z)
            ev.append(np.log(z) + shift)
            ds.append(
                CellDiagnostics(
                    d.maximum_negative_mass,
                    d.maximum_raw_mass_error,
                    d.maximum_repair_l1,
                    pred,
                    conditional,
                    zr,
                    d.return_extent,
                    d.grid_points,
                )
            )
        beta = np.ones(self.n)
        sm = [None] * len(hist)
        sm[-1] = hist[-1]
        for i in range(len(ops) - 1, -1, -1):
            beta = ops[i] @ beta / zs[i]
            q = hist[i] * beta
            sm[i] = q / q.sum()
        H = np.array(hist)
        U = np.array(sm)

        def stats(p):
            m = p @ self.states
            d = self.states[None, :, :] - m[:, None, :]
            C = np.einsum("tn,tni,tnj->tij", p, d, d)
            var = p @ (self.seconds - self.states**2)
            C[:, 0, 0] += var[:, 0]
            C[:, 1, 1] += var[:, 1]
            return m, C

        fm, fc = stats(H)
        ss, sc = stats(U)
        return PositiveHistory(
            float(sum(ev)),
            H,
            U,
            fm,
            ss,
            fc,
            sc,
            self.states,
            tuple(ds),
            np.array(ev),
            "CELL_LAGUERRE_REPAIR_BUDGET_MET",
        )
