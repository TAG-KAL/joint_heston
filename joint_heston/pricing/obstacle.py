"""Constrained real-space Laguerre exercise projection.
Exercise-grid approximation to the continuous stopping problem. Projection
onto sampled obstacle inequalities is explicit and checked, not a posterior
clipping of a reported price. Space/time/sample refinement remain essential.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from ..admissibility import boundary
from ..contracts import Option
from ..contracts.extended import American
from ..model import state
from .realspace import BoundedState


@dataclass(frozen=True)
class ObstacleResult:
    value: float
    european: float
    intrinsic: float
    steps: int
    sampled_obstacle_violation: float
    sampled_upper_violation: float
    maximum_projection_change: float
    status: str
    final_state: object
    time_refinement_change: float | None = None
    notes: str = "Constrained discrete-time exercise approximation. Sample feasibility is not continuum obstacle feasibility or a certified American price."


def _project(target, A, b, tolerance, max_rounds=25):
    """Minimum Euclidean change under sampled linear obstacle constraints.
    Constraint generation avoids passing every collocation row to SLSQP.
    Verify the original, unscaled inequalities before accepting the result.
    """
    if np.max(b - A @ target) <= tolerance:
        return target, 0.0
    norms = np.linalg.norm(A, axis=1)
    nz = norms > 1e-14
    if np.any(~nz & (b - A @ target > tolerance)):
        raise RuntimeError("Infeasible sampled tail constraint")
    y = target.copy()
    active = np.empty(0, int)
    for _ in range(max_rounds):
        gap = b - A @ y
        bad = np.flatnonzero(gap > tolerance)
        if not len(bad):
            return y, float(np.linalg.norm(y - target))
        worst = bad[
            np.argsort(gap[bad] / np.maximum(norms[bad], 1e-14))[-min(24, len(bad)) :]
        ]
        active = np.union1d(active, worst)
        C = A[active] / norms[active, None]
        d = b[active] / norms[active]
        opt = minimize(
            lambda z: 0.5 * np.sum((z - target) ** 2),
            y,
            jac=lambda z: z - target,
            method="SLSQP",
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda z, C=C, d=d: C @ z - d,
                    "jac": lambda z, C=C: C,
                }
            ],
            options={"ftol": 1e-12, "maxiter": 150},
        )
        y = opt.x
        if not np.isfinite(y).all() or np.max(d - C @ y) > max(tolerance, 1e-9):
            raise RuntimeError("Constrained exercise projection failed: " + opt.message)
    if np.max(b - A @ y) > tolerance:
        raise RuntimeError("Sample obstacle projection exhausted constraint budget")
    return y, float(np.linalg.norm(y - target))


def solve_obstacle(
    pricer,
    c,
    S,
    v,
    steps=24,
    collocation_points=61,
    tolerance=1e-7,
    max_dim=900,
    max_eval_entries=5_000_000,
    refine=False,
):
    if (
        not isinstance(c, American)
        or steps < 1
        or collocation_points < 9
        or tolerance <= 0
    ):
        raise ValueError("Invalid obstacle controls")
    v = state(v)
    P = pricer.params
    if (
        not np.isfinite(S)
        or S <= 0
        or not boundary(P)
        or (P.premium != 0 and v.sum() == 0)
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
    if c.maturity == 0 or (stock and P.q == 0 and P.r >= 0):
        return ObstacleResult(
            eur,
            eur,
            intr,
            0,
            0.0,
            0.0,
            0.0,
            "EXACT_EXPIRY" if c.maturity == 0 else "NO_EARLY_EXERCISE_THEOREM",
            None,
        )
    if disc < 0:
        raise ValueError(
            "Constrained obstacle tails currently require nonnegative discount"
        )
    # Include quadrature-state nodes, requested initial variance and a finer log grid.
    # Work in normalized cash/share units. Budget checked before allocating arrays.
    x = np.unique(
        np.r_[
            np.linspace(-min(s.extent, 4.0), min(s.extent, 4.0), collocation_points),
            np.linspace(-0.35, 0.35, collocation_points),
            0.0,
            z,
        ]
    )
    L = np.column_stack([s.log.values(t) for t in x])
    A = s._grid[0][0]
    B = s._grid[1][0]
    a, b = pricer.engine.evaluation(v)
    if (
        G.size > max_dim
        or (A.shape[1] * B.shape[1] + 1) * len(x) * G.size > max_eval_entries
    ):
        raise ValueError("Constrained obstacle workspace exceeds budget")
    V = np.vstack(
        [np.kron(L.T, np.kron(B.T, A.T)), np.kron(L.T, np.kron(b[None, :], a[None, :]))]
    )
    g = np.r_[np.repeat(fun(x), A.shape[1] * B.shape[1]), fun(x)]
    anchor = np.r_[
        np.repeat(s.anchor(x, left, right), A.shape[1] * B.shape[1]),
        s.anchor(x, left, right),
    ]
    obstacle = g - anchor
    # Use the same semigroup and exact anchor forcing, with a cached dense
    # exponential for small systems. Each exercise update uses the shared
    # Galerkin event projection followed by sampled feasibility correction.
    dt = c.maturity / steps
    N = G.size
    mat = sum(
        (q * np.kron(C, np.kron(BB, AA)) for q, (AA, BB, C) in G.terms),
        np.zeros((N, N)),
    )
    M = np.zeros((N + 1, N + 1))
    M[:N, :N] = mat
    M[:N, N] = s.source(0.0, 1.0).ravel(order="F")
    T = np.exp(-disc * dt) * expm(dt * M)
    df = np.exp(-disc * dt)
    st = s.terminal(fun, left, right)
    change = 0.0
    upper = 0.0
    viol = 0.0
    for _ in range(steps):
        y = T @ np.r_[st.coefficients.ravel(order="F"), st.right - st.left]
        cont = BoundedState(
            y[:-1].reshape(G.shape, order="F"), df * st.left, df * st.right
        )
        target = s.exercise(cont, fun, left, right)
        coef, err = _project(
            target.coefficients.ravel(order="F"), V, obstacle, tolerance / scale
        )
        change = max(change, err)
        st = BoundedState(coef.reshape(G.shape, order="F"), left, right)
        vals = V @ coef + anchor
        viol = max(viol, float(max(0.0, np.max(g - vals))) * scale)
        upper = max(upper, float(max(0.0, np.max(vals - 1.0))) * scale)
    value = scale * s.value(st, z, v)
    status = (
        "SAMPLED_OBSTACLE_FEASIBLE_TIME_GRID"
        if viol <= tolerance * 1.1
        and value >= max(intr, eur) - tolerance
        and upper <= tolerance
        else "OBSTACLE_OR_BOUND_REFINEMENT_REQUIRED"
    )
    result = ObstacleResult(
        float(value), float(eur), intr, steps, viol, upper, change, status, st
    )
    if refine:
        from dataclasses import replace

        rr = solve_obstacle(
            pricer,
            c,
            S,
            v,
            2 * steps,
            collocation_points,
            tolerance,
            max_dim,
            max_eval_entries,
            False,
        )
        return replace(rr, time_refinement_change=abs(rr.value - value))
    return result
