"""Matched finite fixed-cell Laguerre likelihood derivatives.
Uses analytic gamma scores, moving Laguerre basis, and RealJet semigroup.
The cell edges are fixed in physical units throughout differentiation. Repair
is piecewise differentiable only; a changing clipping active set is rejected.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec

from ..differentiation.real_jets import RealJet
from ..differentiation.second_order import RING, Jet, solve, stack
from .cell_laguerre import gamma_cell_integrals
from .guarded_grid import FilterAccuracyError


def kron_jet(a, b):
    return Jet.pack([sum(np.kron(a.a[i], b.a[j]) for i, j in ps) for ps in RING.pairs])


def gamma_cell_jet(base, B, edges, eps=1e-9):
    """Integrate analytic derivatives in fixed physical cells. The value
    uses the exact incomplete-gamma antiderivative; derivatives integrate
    the analytic polynomial/density jets, not perturbed parameters.
    """
    k, s = B.k, B.s
    z = edges / base.s
    out = []
    m = []
    exact = gamma_cell_integrals(base, edges)
    for i, (lo, hi) in enumerate(itertools.pairwise(z)):

        def integrand(x):
            if x <= 0 or not np.isfinite(x):
                return np.zeros((4, base.n + 1))
            v = x * base.s
            log = (
                (k - 1) * np.log(v) - v / s - k * s.log() - k.lgamma() + np.log(base.s)
            )
            f = log.exp()
            a = B.values(v) * f
            return np.column_stack([np.asarray(a.a), np.asarray((v * f).a)])

        I, err = quad_vec(integrand, lo, hi, epsabs=eps, epsrel=eps, limit=400)
        if not np.isfinite(I).all() or err > max(
            1e-7, eps * 50 * max(1.0, np.linalg.norm(I))
        ):
            raise ArithmeticError("Gamma derivative quadrature unverified")
        if not np.allclose(I[0, :-1], exact[:, i], rtol=1e-7, atol=1e-8):
            raise ArithmeticError("Gamma jet and exact cell mass disagree")
        out.append(Jet(exact[:, i], *I[1:, :-1]))
        m.append(Jet.pack(I[:, -1]) / out[-1][0])
    return stack(out, axis=1), stack(m)


@dataclass(frozen=True)
class CellLikelihoodJet:
    log_likelihood: Jet
    log_evidence: Jet
    posterior: Jet
    states: Jet
    minimum_active_margin: float
    maximum_base_difference: float


class FixedCellJet:
    def __init__(self, F, d, e=None, mixed=None, kink_tolerance=1e-12):
        if type(F).__name__ != "CellLaguerreFilter":
            raise ValueError(
                "Analytic clipping jet requires the original cell repair, not IPF reconstruction"
            )
        if not F.fixed_cells:
            raise ValueError(
                "Pass explicit fixed physical cell_edges, not moving quantiles"
            )
        d = np.asarray(d, float)
        e = d if e is None else np.asarray(e, float)
        if (
            d.shape != (19,)
            or e.shape != (19,)
            or not np.isfinite([d, e]).all()
            or kink_tolerance < 0
        ):
            raise ValueError("Invalid cell-jet directions")
        self.F = F
        self.R = RealJet(F.direct.generator, d, e, mixed)
        self.kink = kink_tolerance
        self.cache = {}
        self.margin = np.inf
        self.diff = 0.0
        a, ma = gamma_cell_jet(F.engine.bases[0], self.R.a, F.cell_edges[0])
        b, mb = gamma_cell_jet(F.engine.bases[1], self.R.b, F.cell_edges[1])
        self.I = kron_jet(b, a)
        self.L = self.I / self.I[0][None, :]
        self.states = stack(
            [
                kron_jet(Jet(np.ones(len(mb.v))), ma),
                kron_jet(mb, Jet(np.ones(len(ma.v)))),
            ],
            axis=1,
        )
        if not np.allclose(self.states.v, F.states, atol=1e-9):
            raise ArithmeticError("Cell state jet mismatch")

    def kernel(self, tau):
        if tau not in self.cache:
            F = self.F
            K = self.R.kernel(tau)
            A = Jet.pack(
                [
                    np.einsum("rk,ikj->rij", F.bin_integrals, k, optimize=True)
                    for k in K.a
                ]
            )
            raw = self.L.T @ A @ self.I
            expected = F.kernel(tau)[0] * F.h
            # Use the actual primal clipping active set, not a smoothed surrogate.
            original = F.raw[tau]
            self.diff = max(self.diff, float(np.max(abs(raw.v - original))))
            if not np.allclose(raw.v, original, atol=2e-10, rtol=1e-9):
                raise ArithmeticError(
                    "Analytic cell kernel differs from actual finite kernel"
                )
            near = abs(original) <= self.kink
            changing = np.maximum.reduce([abs(x) for x in raw.a[1:]]) > self.kink
            if np.any(near & changing):
                raise FilterAccuracyError(
                    "Repair active set near kink: derivative unverified"
                )
            self.margin = min(self.margin, float(np.min(abs(original))))
            active = original > 0
            pos = Jet.pack([np.maximum(original, 0), *(x * active for x in raw.a[1:])])
            rep = pos / pos.sum(axis=(0, 2))[None, :, None]
            self.diff = max(self.diff, float(np.max(abs(rep.v - expected))))
            self.cache[tau] = rep / F.h
        return self.cache[tau]

    def stationary(self, tau):
        T = self.kernel(tau).sum(axis=0) * self.F.h
        n = self.F.n
        A = T.T - np.eye(n)
        a = [x.copy() for x in A.a]
        a[0][-1] = 1.0
        for x in a[1:]:
            x[-1] = 0.0
        rhs = np.zeros(n)
        rhs[-1] = 1.0
        p = solve(Jet.pack(a), rhs)
        ref = self.F.stationary(tau)
        if np.min(p.v) < -1e-10 or not np.allclose(p.v, ref, atol=1e-8):
            raise FilterAccuracyError(
                "Stationary cell prior not a matched interior solution"
            )
        return p

    def run(self, returns, durations, p0, quote_jets=None):
        """quote_jets maps observation index to callable(states Jet)->log-likelihood Jet.
        Supports fixed prior or differentiated stationary prior. The actual
        base filter is run first, including its original repair guard.
        """
        p = p0 if isinstance(p0, Jet) else Jet(p0)
        F = self.F
        dt = np.broadcast_to(durations, np.shape(returns))
        q = quote_jets or {}
        callbacks = {i: (lambda V, cb=cb: cb(self.states).v) for i, cb in q.items()}
        ref = F.run(returns, dt, p.v, callbacks)
        ev = []
        for i, (r, t) in enumerate(zip(returns, dt)):
            A = self.kernel(float(t))[F._index(r)] / 1.0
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
                "Cell likelihood derivative not matched to finite filter"
            )
        return CellLikelihoodJet(
            evidence.sum(), evidence, p, self.states, self.margin, diff
        )


def quantile_gamma_cell_jet(base, B, edges, eps=1e-9):
    """Analytic moving gamma quantile boundaries by implicit CDF calculus.
    Integrals are differentiated at fixed endpoints, then Leibniz boundary
    terms are added. The target cell reference masses remain constant.
    """
    I, m = gamma_cell_jet(base, B, edges, eps)
    M = I[0] * m
    A = [x.copy() for x in I.a]
    N = [x.copy() for x in M.a]
    ej = [Jet(0.0)]
    k, s = B.k, B.s
    for j, v in enumerate(edges[1:-1], start=1):
        v = float(v)
        F = I[0, :j].sum()
        f = ((k - 1) * np.log(v) - v / s - k * s.log() - k.lgamma()).exp()
        fv = float(f.v * ((base.k - 1) / v - 1 / base.s))
        if f.v <= 0 or not np.isfinite(f.v):
            raise FilterAccuracyError("Degenerate gamma quantile density")
        vx = -F.a[2] / f.v
        vy = -F.a[1] / f.v
        vxy = -(F.a[3] + f.a[2] * vy + f.a[1] * vx + fv * vx * vy) / f.v
        ej.append(Jet(v, vy, vx, vxy))
        L = B.values(v)
        g = f * L
        gv = f.v * (
            base.D.T @ base.values(v) + base.values(v) * ((base.k - 1) / v - 1 / base.s)
        )
        G = v * f
        Gv = f.v + v * fv
        for kidx, dx in enumerate((None, vy, vx, vxy), start=0):
            if not kidx:
                continue
            if kidx in (1, 2):
                delta = g.v * dx
                dm = G.v * dx
            else:
                delta = g.v * vxy + g.a[2] * vy + g.a[1] * vx + gv * vx * vy
                dm = G.v * vxy + G.a[2] * vy + G.a[1] * vx + Gv * vx * vy
            A[kidx][:, j - 1] += delta
            A[kidx][:, j] -= delta
            N[kidx][j - 1] += dm
            N[kidx][j] -= dm
    ej.append(Jet(np.inf))
    out = Jet.pack(A)
    mom = Jet.pack(N) / out[0]
    if max(np.max(abs(x[0])) for x in out.a[1:]) > 1e-7:
        raise ArithmeticError("Moving equal-mass cell derivatives failed normalization")
    return out, mom, tuple(ej)


class CellFilterJet(FixedCellJet):
    """Fixed OR moving equal-gamma-mass cell chain, matched to default filter.
    Fixed cells use the same implementation as FixedCellJet. Moving cells
    include exact implicit quantile derivatives (up to derivative quadrature).
    """

    def __init__(self, F, d, e=None, mixed=None, kink_tolerance=1e-12):
        if F.fixed_cells:
            super().__init__(F, d, e, mixed, kink_tolerance)
            self.edges = tuple(tuple(Jet(x) for x in g) for g in F.cell_edges)
            return
        if type(F).__name__ != "CellLaguerreFilter":
            raise ValueError("Unsupported cell reconstruction")
        d = np.asarray(d, float)
        e = d if e is None else np.asarray(e, float)
        if (
            d.shape != (19,)
            or e.shape != (19,)
            or not np.isfinite([d, e]).all()
            or kink_tolerance < 0
        ):
            raise ValueError("Invalid cell-jet directions")
        self.F = F
        self.R = RealJet(F.direct.generator, d, e, mixed)
        self.kink = kink_tolerance
        self.cache = {}
        self.margin = np.inf
        self.diff = 0.0
        a, ma, ea = quantile_gamma_cell_jet(
            F.engine.bases[0], self.R.a, F.cell_edges[0]
        )
        b, mb, eb = quantile_gamma_cell_jet(
            F.engine.bases[1], self.R.b, F.cell_edges[1]
        )
        self.edges = (ea, eb)
        self.I = kron_jet(b, a)
        self.L = self.I / self.I[0][None, :]
        self.states = stack(
            [
                kron_jet(Jet(np.ones(len(mb.v))), ma),
                kron_jet(mb, Jet(np.ones(len(ma.v)))),
            ],
            axis=1,
        )
        if not np.allclose(self.states.v, F.states, atol=1e-9):
            raise ArithmeticError("Moving cell state jet mismatch")

    def initial(self, v):
        for x, edges in zip(v, self.edges):
            for edge in edges[1:-1]:
                if abs(x - edge.v) <= 1e-10 * max(1.0, abs(x)) and any(
                    abs(z) > 1e-12 for z in edge.a[1:]
                ):
                    raise FilterAccuracyError(
                        "Moving initial cell assignment at a kink"
                    )
        return Jet(self.F.initial(v))
