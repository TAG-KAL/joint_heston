"""Payoff-lifted Laguerre American VI with adaptive constraint exchange.
The intrinsic payoff is represented EXACTLY, including its kink. The unknown
is the nonnegative continuation premium. Only the premium is projected into
Laguerre modes. The generator applied to the payoff contains a delta source
at the strike, inserted weakly by the exact basis evaluation at zero.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, ndtr

from ..admissibility import boundary
from ..contracts import Option
from ..contracts.extended import American
from ..model import state
from .implicit_obstacle import ComplementarityError, ImplicitVI


@dataclass(frozen=True)
class LiftedAmericanResult:
    value: float
    european: float
    intrinsic: float
    status: str
    steps: int
    max_kkt_residual: float
    max_sample_violation: float
    holdout_violation: float
    active_constraints: int
    exchange_rounds: int
    coefficients: object
    candidate_violation: float = 0.0
    notes: str = "Payoff-lifted finite implicit Euler VI. Holdout checks are sampled, not a global obstacle or continuum certificate."


def payoff_lift_source(s, kind):
    """(A-discount)g projected in the original tensor basis. For normalized
    vanilla payoffs g'' + (-1+2*stock)g' is delta_0; no numerical kink smear.
    """
    g = s.generator
    P = g.engine.params
    x, w, L = s.quadrature()
    stock = g.stock
    mu = g.mu
    sig = P.sigma_j
    if kind == "put" and not stock:
        pay = -np.expm1(np.minimum(x, 0))
        der = -np.exp(np.minimum(x, 0)) * (x < 0)
        J = ndtr((-x - mu) / sig) - np.exp(
            x + mu + sig * sig / 2 + log_ndtr((-x - mu - sig * sig) / sig)
        )
    elif kind == "call" and stock:
        pay = -np.expm1(-np.maximum(x, 0))
        der = np.exp(-np.maximum(x, 0)) * (x > 0)
        J = ndtr((x + mu) / sig) - np.exp(
            -x - mu + sig * sig / 2 + log_ndtr((x + mu - sig * sig) / sig)
        )
    else:
        raise ValueError("Payoff lift requires the matching bounded numeraire")
    cash = L @ (w * (g.drift * der + g.lam * (J - pay) - g.discount * pay))
    return g.one[:, :, None] * cash + 0.5 * g.var[:, :, None] * s.log.values(0.0)


def solve_lifted_american(
    pricer,
    c,
    S,
    v,
    steps=24,
    collocation_points=17,
    tolerance=1e-4,
    max_dim=900,
    max_rows=30000,
    exchange_batch=24,
    max_exchange=6,
    rho=1.0,
    maxiter=3000,
):
    if (
        not isinstance(c, American)
        or steps < 1
        or collocation_points < 9
        or tolerance <= 0
        or exchange_batch < 1
        or max_exchange < 0
        or max_rows < 1
    ):
        raise ValueError("Invalid lifted VI controls")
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
    stock, fun, _, _ = pricer.options._payoff(o)
    s = pricer.options.solver(stock)
    G = s.generator.G
    disc = s.generator.discount
    scale = S if stock else c.strike
    z = np.log(S / c.strike)
    intr = scale * float(fun(z))
    eur = pricer.options.price(o, S, v)
    if c.maturity == 0 or stock and P.q == 0 and P.r >= 0:
        return LiftedAmericanResult(
            eur,
            eur,
            intr,
            "EXACT_EXPIRY" if c.maturity == 0 else "NO_EARLY_EXERCISE_THEOREM",
            0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            None,
        )
    if disc < 0:
        raise ValueError("Lifted stopping requires nonnegative discount")
    if G.size > max_dim:
        raise ValueError("Lifted VI dimension budget exceeded")
    # Focus log grid on the exercise region and use variance quadrature plus
    # the requested state. Candidate rows are checked independently each step.
    x = np.unique(
        np.r_[
            np.linspace(-min(s.extent, 3.0), min(s.extent, 3.0), collocation_points),
            np.linspace(-0.4, 0.4, collocation_points),
            0.0,
            z,
        ]
    )
    xx = np.unique(np.r_[x, (x[:-1] + x[1:]) / 2])
    vv = [np.unique(np.r_[g, v[j]]) for j, g in enumerate(s._variance_nodes)]
    ww = [np.unique(np.r_[g, (g[:-1] + g[1:]) / 2]) for g in vv]

    def grid(a, b, xx):
        a, b = [base.values(y) for base, y in zip(pricer.engine.bases, (a, b))]
        L = np.column_stack([s.log.values(t) for t in xx])
        n = a.shape[1] * b.shape[1]
        return np.kron(L.T, np.kron(b.T, a.T)), np.repeat(1 - fun(xx), n)

    if len(xx) * len(ww[0]) * len(ww[1]) > max_rows:
        raise ValueError("Lifted VI candidate grid exceeds row budget")
    V, hi = grid(vv[0], vv[1], x)
    W, wh = grid(ww[0], ww[1], xx)
    N = G.size
    dt = c.maturity / steps
    M = sum(
        (q * np.kron(C, np.kron(B, A)) for q, (A, B, C) in G.terms), np.zeros((N, N))
    ) - disc * np.eye(N)
    A = np.eye(N) - dt * M
    src = payoff_lift_source(s, c.kind).ravel(order="F")
    y = np.zeros(N)
    eps = tolerance / scale
    solver = ImplicitVI(A, V, np.zeros(len(V)), hi, rho, eps, maxiter)
    kkt = sample = hold = 0.0
    rounds = 0
    used = set()
    dual = None
    for _ in range(steps):
        rhs = y + dt * src
        start = y.copy()
        for j in range(max_exchange + 1):
            y, dual, info = solver.solve(rhs, start, dual)
            values = W @ y
            viol = np.maximum(-values, values - wh)
            worst = max(0.0, float(viol.max()))
            if worst <= eps or j == max_exchange:
                break
            ids = [
                i for i in np.argsort(viol)[::-1] if viol[i] > eps and i not in used
            ][:exchange_batch]
            if not ids:
                break
            if len(V) + len(ids) > max_rows:
                raise ComplementarityError("Adaptive constraint row budget exceeded")
            used.update(ids)
            V = np.vstack([V, W[ids]])
            hi = np.r_[hi, wh[ids]]
            solver = ImplicitVI(A, V, np.zeros(len(V)), hi, rho, eps, maxiter)
            dual = None
            start = y
            rounds += 1
        kkt = max(kkt, *info[:3])
        p = V @ y
        sample = max(sample, scale * float(max(0.0, np.max(-p), np.max(p - hi))))
        hold = max(hold, scale * worst)
    coef = y.reshape(G.shape, order="F")
    l1, l2 = pricer.engine.evaluation(v)
    price = intr + scale * float(np.einsum("i,j,k,ijk", l1, l2, s.log.values(z), coef))
    # Independent points never used in constraint exchange. Evaluate by tensor
    # contraction, avoiding materializing another large collocation matrix.
    xv = (xx[1:] + xx[:-1]) / 2
    vg = [(g[1:] + g[:-1]) / 2 for g in ww]
    L = np.column_stack([s.log.values(t) for t in xv])
    av, bv = [basis.values(nodes) for basis, nodes in zip(pricer.engine.bases, vg)]
    check = np.einsum("ia,jb,kc,ijk->abc", av, bv, L, coef, optimize=True)
    independent = scale * float(max(0.0, np.max(-check), np.max(check - (1 - fun(xv)))))
    status = (
        "FINITE_LIFTED_VI_MET"
        if max(sample, hold, independent) <= 1.1 * tolerance
        and price >= max(eur, intr) - tolerance
        else "OBSTACLE_OR_BOUND_REFINEMENT_REQUIRED"
    )
    return LiftedAmericanResult(
        price,
        eur,
        intr,
        status,
        steps,
        kkt,
        sample,
        independent,
        len(V),
        rounds,
        coef,
        hold,
    )
