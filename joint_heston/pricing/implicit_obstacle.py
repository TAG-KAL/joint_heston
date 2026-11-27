"""Implicit time-discrete variational inequality in the existing Laguerre space.

Solve A c - rhs = V.T lambda, V c >= b, lambda >= 0,
lambda * (V c-b)=0. ADMM is a numerical root solver, not a proof of
convergence for the nonsymmetric Galerkin matrix. Explicit KKT checks decide
whether a step is usable. Fixed exercise tails are valid for nonnegative
cash/share discount. No post-hoc price clipping.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import eigvalsh, lu_factor, lu_solve

from ..admissibility import boundary
from ..contracts import Option
from ..contracts.extended import American
from ..model import state
from .realspace import BoundedState


@dataclass(frozen=True)
class ComplementarityResult:
    value: float
    european: float
    intrinsic: float
    steps: int
    sampled_obstacle_violation: float
    sampled_upper_violation: float
    stationarity_residual: float
    complementarity_residual: float
    maximum_iterations: int
    status: str
    final_state: object
    time_refinement_change: float | None = None
    validation_obstacle_violation: float = 0.0
    validation_upper_violation: float = 0.0
    notes: str = "Implicit Euler finite collocation VI; KKT residuals are finite-system checks, not continuum error bounds."


class ComplementarityError(RuntimeError):
    pass


class ImplicitVI:
    """Reusable nonsymmetric affine VI solver with lower/upper linear bounds.
    Rows are scaled for conditioning. Bounds at unscaled sample points are
    checked by the caller. Coercivity is a sufficient finite uniqueness test.
    """

    def __init__(self, A, V, lower, upper=None, rho=1.0, tolerance=1e-7, maxiter=3000):
        A = np.asarray(A, float)
        V = np.asarray(V, float)
        lower = np.asarray(lower, float)
        if (
            A.ndim != 2
            or A.shape[0] != A.shape[1]
            or V.ndim != 2
            or V.shape[1] != len(A)
            or lower.shape != (len(V),)
            or rho <= 0
            or tolerance <= 0
            or maxiter < 1
        ):
            raise ValueError("Invalid VI controls")
        upper = np.full(len(V), np.inf) if upper is None else np.asarray(upper, float)
        if (
            upper.shape != lower.shape
            or np.any(lower > upper)
            or not np.isfinite(A).all()
            or not np.isfinite(V).all()
            or not np.isfinite(lower).all()
            or np.isnan(upper).any()
        ):
            raise ValueError("Invalid VI bounds or matrix")
        if eigvalsh((A + A.T) / 2, subset_by_index=[0, 0])[0] <= 0:
            raise ComplementarityError(
                "Implicit matrix is not coercive; refine time step or change basis"
            )
        self.norms = np.maximum(np.linalg.norm(V, axis=1), 1e-8)
        self.V = V / self.norms[:, None]
        self.lo = lower / self.norms
        self.hi = upper / self.norms
        self.A = A
        self.rho = rho
        self.tol = tolerance
        self.maxiter = maxiter
        self.gram = self.V.T @ self.V
        self.lu = lu_factor(A + rho * self.gram)
        self.VT = self.V.T.copy()

    def solve(self, rhs, x0=None, dual0=None):
        rhs = np.asarray(rhs, float)
        V = self.V
        rho = self.rho
        x = np.zeros_like(rhs) if x0 is None else np.array(x0, float, copy=True)
        u = np.zeros(len(V)) if dual0 is None else np.array(dual0, float, copy=True)
        y = np.clip(V @ x + u, self.lo, self.hi)
        lu = self.lu
        for i in range(1, self.maxiter + 1):
            x = lu_solve(lu, rhs + rho * self.VT @ (y - u))
            q = V @ x
            y = np.clip(q + u, self.lo, self.hi)
            u += q - y
            if i % 10 == 0 or i == 1 or i == self.maxiter:
                # Normal cone multiplier sign follows from the clip operation.
                primal = float(np.max(abs(q - y) * self.norms))
                station = float(
                    np.linalg.norm(self.A @ x - rhs + rho * self.VT @ u, np.inf)
                )
                comp = float(np.max(abs(rho * u * (q - y))))
                if max(primal, station, comp) <= self.tol:
                    return x, u * (rho / self.rho), (primal, station, comp, i)
                # Residual balancing, preserving the unscaled dual multiplier.
                if i % 100 == 0 and i < self.maxiter:
                    new = rho
                    if primal > 10 * max(station, self.tol) and rho < 1000:
                        new = 2 * rho
                    elif station > 10 * max(primal, self.tol) and rho > 0.001:
                        new = rho / 2
                    if new != rho:
                        u *= rho / new
                        rho = new
                        lu = lu_factor(self.A + rho * self.gram)
        raise ComplementarityError(
            f"VI iteration limit: primal {primal:.4g}, stationarity {station:.4g}, complementarity {comp:.4g}"
        )


def solve_implicit_obstacle(
    pricer,
    c,
    S,
    v,
    steps=24,
    collocation_points=31,
    tolerance=1e-6,
    max_dim=900,
    max_eval_entries=5_000_000,
    rho=1.0,
    maxiter=3000,
    refine=False,
):
    if (
        not isinstance(c, American)
        or steps < 1
        or collocation_points < 9
        or tolerance <= 0
    ):
        raise ValueError("Invalid implicit obstacle controls")
    v = state(v)
    P = pricer.params
    if (
        not np.isfinite(S)
        or S <= 0
        or not boundary(P)
        or P.premium != 0
        and v.sum() == 0
    ):
        raise ValueError("Invalid state or Q measure")
    o = Option(c.strike, c.maturity, c.kind)
    base = pricer.options
    stock, fun, left, right = base._payoff(o)
    s = base.solver(stock)
    G = s.generator.G
    disc = s.generator.discount
    scale = S if stock else c.strike
    z = np.log(S / c.strike)
    intr = scale * float(fun(z))
    eur = base.price(o, S, v)
    if c.maturity == 0 or stock and P.q == 0 and P.r >= 0:
        return ComplementarityResult(
            eur,
            eur,
            intr,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            "EXACT_EXPIRY" if c.maturity == 0 else "NO_EARLY_EXERCISE_THEOREM",
            None,
        )
    if disc < 0:
        raise ValueError("Implicit exercise tails require nonnegative discount")
    # Core sampling plus a separate requested-state row; quadrature nodes capture
    # both low and high variance. The finite inequality is not global in state.
    x = np.unique(
        np.r_[
            np.linspace(-min(s.extent, 3.0), min(s.extent, 3.0), collocation_points),
            np.linspace(-0.4, 0.4, collocation_points),
            0.0,
            z,
        ]
    )
    L = np.column_stack([s.log.values(t) for t in x])
    B1 = s._grid[0][0]
    B2 = s._grid[1][0]
    a, b = pricer.engine.evaluation(v)
    N = G.size
    if N > max_dim or (B1.shape[1] * B2.shape[1] + 1) * len(x) * N > max_eval_entries:
        raise ValueError("Implicit VI workspace exceeds budget")
    V = np.vstack(
        [
            np.kron(L.T, np.kron(B2.T, B1.T)),
            np.kron(L.T, np.kron(b[None, :], a[None, :])),
        ]
    )
    g = np.r_[np.repeat(fun(x), B1.shape[1] * B2.shape[1]), fun(x)]
    anchor = np.r_[
        np.repeat(s.anchor(x, left, right), B1.shape[1] * B2.shape[1]),
        s.anchor(x, left, right),
    ]
    dt = c.maturity / steps
    mat = sum(
        (q * np.kron(C, np.kron(BB, AA)) for q, (AA, BB, C) in G.terms),
        np.zeros((N, N)),
    ) - disc * np.eye(N)
    # Fixed anchor: discount of the anchor is a source, not zero. Project it
    # directly over the correction test functions (they are L1, although anchor
    # itself is not L2). The far-left/right stopping tails are fixed at payoff.
    qx, qw, QL = s.quadrature()
    src = s.source(left, right).ravel(order="F") - disc * (
        s.generator.one[:, :, None] * (QL @ (qw * s.anchor(qx, left, right)))
    ).ravel(order="F")
    A = np.eye(N) - dt * mat
    solver = ImplicitVI(A, V, g - anchor, 1 - anchor, rho, tolerance / scale, maxiter)
    y = s.terminal(fun, left, right).coefficients.ravel(order="F")
    dual = None
    pr = st = co = 0.0
    it = 0
    viol = upper = 0.0
    for _ in range(steps):
        y, dual, err = solver.solve(y + dt * src, y, dual)
        pr = max(pr, err[0])
        st = max(st, err[1])
        co = max(co, err[2])
        it = max(it, err[3])
        vals = V @ y + anchor
        viol = max(viol, float(max(0.0, np.max(g - vals))) * scale)
        upper = max(upper, float(max(0.0, np.max(vals - 1))) * scale)
    final = BoundedState(y.reshape(G.shape, order="F"), left, right)
    value = scale * s.value(final, z, v)
    status = (
        "FINITE_VI_KKT_MET"
        if value >= max(intr, eur) - tolerance and max(viol, upper) <= 1.1 * tolerance
        else "OBSTACLE_OR_BOUND_REFINEMENT_REQUIRED"
    )
    # Independent interlaced grid: do not equate collocation feasibility with global feasibility.
    xv = (x[:-1] + x[1:]) / 2
    Lv = np.column_stack([s.log.values(t) for t in xv])
    nodes = [
        np.unique(np.r_[vv, (vv[1:] + vv[:-1]) / 2, v[j]])
        for j, vv in enumerate(s._variance_nodes)
    ]
    Bv = [basis.values(g) for basis, g in zip(pricer.engine.bases, nodes)]
    vv = np.einsum(
        "ia,jb,kc,ijk->abc", Bv[0], Bv[1], Lv, final.coefficients, optimize=True
    ) + s.anchor(xv, left, right)
    hv = scale * float(max(0, np.max(fun(xv) - vv)))
    hu = scale * float(max(0, np.max(vv - 1)))
    if max(hv, hu) > tolerance:
        status = "HOLDOUT_OBSTACLE_OR_BOUND_REFINEMENT_REQUIRED"
    result = ComplementarityResult(
        float(value),
        float(eur),
        intr,
        steps,
        viol,
        upper,
        st,
        co,
        it,
        status,
        final,
        validation_obstacle_violation=hv,
        validation_upper_violation=hu,
    )
    if refine:
        finer = solve_implicit_obstacle(
            pricer,
            c,
            S,
            v,
            2 * steps,
            collocation_points,
            tolerance,
            max_dim,
            max_eval_entries,
            rho,
            maxiter,
            False,
        )
        return replace(finer, time_refinement_change=abs(finer.value - value))
    return result
