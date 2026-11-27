"""Continuous-time penalized obstacle equation in the shared Laguerre space."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ..contracts import Option
from .realspace import BoundedState


@dataclass(frozen=True)
class AmericanResult:
    value: float
    european: float
    intrinsic: float
    penalty: float
    sampled_obstacle_violation: float
    steps: int
    status: str
    refinement_change: float | None = None


def solve_american(
    pricer,
    c,
    S,
    v,
    penalty=300.0,
    rtol=2e-6,
    atol=1e-8,
    max_dim=1200,
    max_eval_entries=20_000_000,
):
    if penalty <= 0 or rtol <= 0 or atol <= 0:
        raise ValueError("Positive penalty and tolerances required")
    o = Option(c.strike, c.maturity, c.kind)
    base = pricer.options
    stock, fun, left, right = base._payoff(o)
    s = base.solver(stock)
    disc = s.generator.discount
    G = s.generator.G
    scale = S if stock else c.strike
    z = np.log(S / c.strike)
    intr = scale * float(fun(z))
    eur = base.price(o, S, v)
    if c.maturity == 0:
        return AmericanResult(intr, intr, intr, penalty, 0.0, 0, "EXACT_EXPIRY")
    if disc < 0:
        raise ValueError("Penalty tails currently require nonnegative discount rate")
    if stock and pricer.params.q == 0 and pricer.params.r >= 0:
        return AmericanResult(
            eur, eur, intr, penalty, 0.0, 0, "NO_EARLY_EXERCISE_THEOREM"
        )
    if G.size > max_dim:
        raise ValueError(
            "Dense stiff obstacle solve exceeds max_dim; lower spectral resolution or use Bermudan grid"
        )
    x, w, L = s.quadrature()
    A, wa = s._grid[0]
    B, wb = s._grid[1]  # evaluation/projection matrices for weak penalty term
    if len(wa) * len(wb) * len(x) * G.size > max_eval_entries:
        raise ValueError("Obstacle collocation workspace exceeds max_eval_entries")
    V = np.kron(L.T, np.kron(B.T, A.T))
    W = np.kron(w, np.kron(wb, wa))
    Proj = V.T * W
    g = np.broadcast_to(fun(x), (len(wa), len(wb), len(x))).ravel(order="F")
    anchor = np.broadcast_to(
        s.anchor(x, left, right), (len(wa), len(wb), len(x))
    ).ravel(order="F")
    mat = sum(
        (q * np.kron(C, np.kron(BB, AA)) for q, (AA, BB, C) in G.terms),
        np.zeros((G.size, G.size)),
    ) - disc * np.eye(G.size)
    src = s.source(left, right).ravel(order="F")
    init = s.terminal(fun, left, right).coefficients.ravel(order="F")

    def tail(t):
        return penalty / (penalty + disc) + disc / (penalty + disc) * np.exp(
            -(penalty + disc) * t
        )

    def rhs(t, y):
        h = tail(t)
        ex = np.maximum(g - V @ y - h * anchor, 0.0)
        return mat @ y + h * src + penalty * (Proj @ (ex - (1 - h) * anchor))

    def jac(t, y):
        active = g - V @ y - tail(t) * anchor > 0
        return mat - penalty * (Proj[:, active] @ V[active, :])

    sol = solve_ivp(
        rhs, (0, c.maturity), init, method="BDF", jac=jac, rtol=rtol, atol=atol
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    h = tail(c.maturity)
    y = sol.y[:, -1]
    val = scale * s.value(
        BoundedState(y.reshape(G.shape, order="F"), h * left, h * right), z, v
    )
    viol = scale * max(0.0, float(np.max(g - V @ y - h * anchor)))
    status = (
        "PENALTY_APPROXIMATION"
        if val >= max(intr, eur) - 1e-5
        else "OBSTACLE_OR_SPECTRAL_VIOLATION"
    )
    return AmericanResult(float(val), eur, intr, penalty, viol, len(sol.t) - 1, status)


def refine_american(pricer, c, S, v, penalty=300.0, **kw):
    from dataclasses import replace

    a = solve_american(pricer, c, S, v, penalty, **kw)
    b = solve_american(pricer, c, S, v, 2 * penalty, **kw)
    return replace(b, refinement_change=abs(b.value - a.value))
