"""Positive cell-Laguerre transition with CIR-marginal constraints.
The positive reconstruction is an IPF (KL projection) of the clipped kernel,
not the original Galerkin semigroup. The two target-cell marginal laws are
computed independently from the exact noncentral-chi-square CIR transition,
then averaged over the source reference gamma cells. All distortion, including
support injection and IPF, is charged to the inherited repair budget.
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import gammainc, roots_legendre
from scipy.stats import gamma, ncx2

from .cell_laguerre import CellDiagnostics, CellLaguerreFilter
from .guarded_grid import FilterAccuracyError


def cir_cell_transition(factor, reference, edges, tau, measure="P", nodes=48):
    if not np.isfinite(tau) or tau <= 0 or measure not in ("P", "Q") or nodes < 8:
        raise ValueError("Invalid CIR transition controls")
    kap = factor.kappa_p if measure == "P" else factor.kappa_q
    sigma = factor.sigma
    k = factor.k
    decay = np.exp(-kap * tau)
    c = sigma**2 * (-np.expm1(-kap * tau)) / (4 * kap)
    g, w = roots_legendre(nodes)
    u = gammainc(reference.k, np.asarray(edges) / reference.s)
    rows = []
    for l, h in itertools.pairwise(u):
        if h <= l:
            raise ValueError("CIR source cell has zero reference probability")
        v = gamma.ppf((l + h) / 2 + (h - l) * g / 2, reference.k, scale=reference.s)
        nc = v * decay / c
        cdf = ncx2.cdf(np.asarray(edges)[None, :] / c, 2 * k, nc[:, None])
        cdf[:, 0] = 0.0
        cdf[:, -1] = 1.0
        p = np.maximum(np.diff(cdf, axis=1), 0.0)
        rows.append((w / 2) @ p)
    R = np.array(rows)
    if not np.isfinite(R).all() or np.max(abs(R.sum(1) - 1)) > 1e-10:
        raise FilterAccuracyError("CIR marginal integration failed")
    return R


@dataclass(frozen=True)
class MarginalDiagnostics:
    maximum_cir_marginal_error: float
    maximum_cir_quadrature_change: float
    maximum_support_injection: float
    maximum_ipf_iterations: int
    maximum_repair_l1: float


class MarginalCellLaguerreFilter(CellLaguerreFilter):
    def __init__(
        self,
        *args,
        marginal_nodes=48,
        marginal_tolerance=1e-10,
        marginal_quadrature_tolerance=1e-4,
        support_epsilon=1e-12,
        max_ipf_iterations=3000,
        **kw,
    ):
        super().__init__(*args, **kw)
        if (
            marginal_nodes < 8
            or not 0 < marginal_tolerance < 1
            or not 0 < marginal_quadrature_tolerance < 1
            or not 0 < support_epsilon < 1e-4
            or max_ipf_iterations < 1
        ):
            raise ValueError("Invalid marginal reconstruction controls")
        self.marginal_nodes = marginal_nodes
        self.marginal_tolerance = marginal_tolerance
        self.marginal_quadrature_tolerance = marginal_quadrature_tolerance
        self.support_epsilon = support_epsilon
        self.max_ipf_iterations = max_ipf_iterations
        self.marginal_diagnostics = {}

    def kernel(self, tau):
        if tau in self.marginal_diagnostics:
            return self.cache[tau]
        _, d, _ = super().kernel(tau)
        raw = self.raw[tau]
        P = self.engine.params
        measure = self.direct.generator.measure
        low = [
            cir_cell_transition(f, b, g, tau, measure, self.marginal_nodes)
            for f, b, g in zip(P.factors, self.engine.bases, self.cell_edges)
        ]
        high = [
            cir_cell_transition(f, b, g, tau, measure, 2 * self.marginal_nodes)
            for f, b, g in zip(P.factors, self.engine.bases, self.cell_edges)
        ]
        quad = max(float(np.max(abs(a - b))) for a, b in zip(low, high))
        if quad > self.marginal_quadrature_tolerance:
            raise FilterAccuracyError(
                f"CIR marginal quadrature change {quad:.6g} exceeds tolerance"
            )
        n1, n2 = map(len, self.nodes)
        nr = len(self.grid)
        rep = np.empty_like(raw)
        maxerr = 0.0
        maxiter = 0
        inject = 0.0
        for i in range(self.n):
            a = high[0][i % n1]
            b = high[1][i // n1]
            X = np.maximum(raw[:, i, :], 0).reshape(nr, n2, n1)
            total = float(X.sum())
            X = X / total
            # IPF only needs aggregate terminal-cell probabilities. Preserve the
            # conditional return distribution within each target cell except for
            # explicit tiny support injection.
            ret = X.sum(axis=(1, 2))
            support = ret[:, None, None] * b[None, :, None] * a[None, None, :]
            X = (1 - self.support_epsilon) * X + self.support_epsilon * support
            inject = max(inject, self.support_epsilon)
            for it in range(1, self.max_ipf_iterations + 1):
                s = X.sum(axis=(0, 1))
                r = np.divide(a, s, out=np.zeros_like(a), where=s > 0)
                X *= r[None, None, :]
                s = X.sum(axis=(0, 2))
                r = np.divide(b, s, out=np.zeros_like(b), where=s > 0)
                X *= r[None, :, None]
                err = max(
                    float(np.max(abs(X.sum(axis=(0, 1)) - a))),
                    float(np.max(abs(X.sum(axis=(0, 2)) - b))),
                )
                if err <= self.marginal_tolerance:
                    break
            if err > self.marginal_tolerance:
                raise FilterAccuracyError(
                    f"CIR marginal IPF residual {err:.6g} exceeds tolerance"
                )
            maxerr = max(maxerr, err)
            maxiter = max(maxiter, it)
            rep[:, i, :] = X.reshape(nr, self.n)
        change = float(np.max(abs(rep - raw).sum(axis=(0, 2))))
        diag = CellDiagnostics(
            d.maximum_negative_mass,
            d.maximum_raw_mass_error,
            change,
            np.nan,
            np.nan,
            np.nan,
            d.return_extent,
            d.grid_points,
        )
        self.cache[tau] = (rep / self.h, diag, rep.sum(0))
        self.marginal_diagnostics[tau] = MarginalDiagnostics(
            maxerr, quad, inject, maxiter, change
        )
        return self.cache[tau]

    def run(self, *args, **kw):
        H = super().run(*args, **kw)
        return replace(H, status="MARGINAL_CELL_REPAIR_BUDGET_MET")
