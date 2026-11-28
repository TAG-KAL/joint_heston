"""Adaptive empirical refinement, separate from continuum certificates.
Three independent refinement axes for direct pricing; no tolerance claim based
solely on two coincident values. Exhaustion returns explicit failure status.
"""

import itertools
from dataclasses import dataclass

import numpy as np

from ..engine import Engine
from ..pricing.unified import PricingEngine


@dataclass(frozen=True)
class AccuracyResult:
    value: object
    status: str
    history: tuple
    tolerance: float
    estimated_change: float
    notes: str = "Empirical refinement only; not a certified continuum error."


class AdaptiveEngine:
    def __init__(
        self,
        params,
        atol=1e-4,
        rtol=1e-4,
        cutoffs=(6, 10, 16, 24),
        log_modes=(16, 24, 32, 40),
        density_nodes=48,
        log_scale=8.0,
        jump_nodes=48,
        quad_nodes=120,
    ):
        if (
            atol <= 0
            or rtol < 0
            or len(cutoffs) < 3
            or len(log_modes) < 3
            or any(b <= a for a, b in itertools.pairwise(cutoffs))
            or any(b <= a for a, b in itertools.pairwise(log_modes))
        ):
            raise ValueError(
                "Increasing refinement grids of at least three levels required"
            )
        self.params = params
        self.atol = atol
        self.rtol = rtol
        self.cutoffs = tuple(cutoffs)
        self.log_modes = tuple(log_modes)
        self.density_nodes = density_nodes
        self.log_scale = log_scale
        self.jump_nodes = jump_nodes
        self.quad_nodes = quad_nodes
        self._engines = {}
        self._pricers = {}

    def engine(self, n, d=None):
        key = (n, self.density_nodes if d is None else d)
        if key not in self._engines:
            self._engines[key] = Engine(self.params, *key)
        return self._engines[key]

    def transform(self, args, tau, v, method="triangular", *, backend=None):
        if method == "reduced":
            raise ValueError(
                "Use trained finite compression interface for reduced mode"
            )
        hist = []
        prev = None
        passed = 0
        diff = np.inf
        for n in self.cutoffs:
            E = self.engine(n)
            res = E.evaluate(args, tau, v, method, backend=backend)
            x = res.value
            tol = self.atol + self.rtol * abs(x)
            diff = abs(x - prev) if prev is not None else np.inf
            hist.append({"n": n, "value": x, "change": diff})
            passed = passed + 1 if diff <= tol else 0
            prev = x
            if passed >= 2:
                break
        # independently refine rational quadrature if active
        if args.omega not in (0, 1) and self.params.premium != 0:
            q = (
                self.engine(n, 2 * self.density_nodes)
                .evaluate(args, tau, v, method, backend=backend)
                .value
            )
            dd = abs(q - x)
            hist.append(
                {
                    "n": n,
                    "density_nodes": 2 * self.density_nodes,
                    "value": q,
                    "change": dd,
                }
            )
            x = q
            diff = max(diff, dd)
            tol = self.atol + self.rtol * abs(x)
        return AccuracyResult(
            x,
            "REFINEMENT_TOLERANCE_MET"
            if passed >= 2 and diff <= tol
            else "CONVERGENCE_UNVERIFIED",
            tuple(hist),
            tol,
            diff,
        )

    def _pricer(self, n, m, scale, jumps, quad):
        key = (n, m, scale, jumps, quad)
        if key not in self._pricers:
            self._pricers[key] = PricingEngine(
                self.engine(n),
                log_modes=m,
                log_scale=scale,
                jump_nodes=jumps,
                quad_nodes=quad,
            )
        return self._pricers[key]

    def surface(self, contracts, S, v):
        cs = tuple(contracts)
        if not cs:
            raise ValueError("No contracts")
        hist = []
        prev = None
        passed = 0
        diff = np.inf
        ratio = np.inf
        from ..contracts.continuous import ContinuousBarrier

        def run(n, m, s, j, q, remote=2.0):
            pr = self._pricer(n, m, s, j, q)
            return np.array(
                [
                    pr.price(
                        c,
                        S,
                        v,
                        barrier_modes=m,
                        barrier_nodes=max(q, 2 * m + 2),
                        remote_width=remote,
                    )
                    if isinstance(c, ContinuousBarrier)
                    else pr.price(c, S, v)
                    for c in cs
                ]
            )

        # joint refinements then separate perturbation of each axis
        for i in range(max(len(self.cutoffs), len(self.log_modes))):
            n = self.cutoffs[min(i, len(self.cutoffs) - 1)]
            m = self.log_modes[min(i, len(self.log_modes) - 1)]
            x = run(n, m, self.log_scale, self.jump_nodes, self.quad_nodes)
            tolvec = self.atol + self.rtol * abs(x)
            tol = float(np.min(tolvec))
            diff = np.max(abs(x - prev)) if prev is not None else np.inf
            ratio = (
                float(np.max(abs(x - prev) / tolvec)) if prev is not None else np.inf
            )
            hist.append(
                {"n": n, "m": m, "axis": "joint", "value": x, "change": float(diff)}
            )
            passed = passed + 1 if ratio <= 1 else 0
            prev = x
            if passed >= 2:
                break
        checks = [
            (
                "variance",
                n + max(2, n // 4),
                m,
                self.log_scale,
                self.jump_nodes,
                self.quad_nodes,
            ),
            (
                "log",
                n,
                m + max(4, m // 4),
                self.log_scale,
                self.jump_nodes,
                self.quad_nodes,
            ),
            ("scale", n, m, self.log_scale * 1.15, self.jump_nodes, self.quad_nodes),
            (
                "quadrature",
                n,
                m,
                self.log_scale,
                2 * self.jump_nodes,
                2 * self.quad_nodes,
            ),
        ]
        for axis, nn, mm, s, j, q in checks:
            y = run(nn, mm, s, j, q)
            d = float(np.max(abs(y - x)))
            diff = max(diff, d)
            ratio = max(ratio, float(np.max(abs(y - x) / tolvec)))
            hist.append({"n": nn, "m": mm, "axis": axis, "value": y, "change": d})
        if any(
            isinstance(c, ContinuousBarrier) and (c.lower is None or c.upper is None)
            for c in cs
        ):
            y = run(n, m, self.log_scale, self.jump_nodes, self.quad_nodes, 3.0)
            d = float(np.max(abs(y - x)))
            diff = max(diff, d)
            ratio = max(ratio, float(np.max(abs(y - x) / tolvec)))
            hist.append(
                {"n": n, "m": m, "axis": "remote_boundary", "value": y, "change": d}
            )
        return AccuracyResult(
            x,
            "REFINEMENT_TOLERANCE_MET"
            if passed >= 2 and ratio <= 1
            else "CONVERGENCE_UNVERIFIED",
            tuple(hist),
            tol,
            float(diff),
            notes="Empirical spectral/quadrature refinement only; exercise and discrete monitoring schedules are contract inputs, not continuously refined.",
        )

    def price(self, contract, S, v):
        res = self.surface([contract], S, v)
        return AccuracyResult(
            float(res.value[0]),
            res.status,
            res.history,
            res.tolerance,
            res.estimated_change,
            res.notes,
        )
