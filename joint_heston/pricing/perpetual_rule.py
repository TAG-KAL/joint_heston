"""Solve periodic basis-feedback perpetual marks with the common P/Q matrices.
The finite cell Markov approximation averages gamma-Laguerre test functions.
A small, explicit positivity repair is allowed only under a supplied budget.
Finite recursion uses a caller-specified terminal mark; stationary iteration
reports Bellman residual and dependence on different positive terminal anchors.
No claim of unique continuum or infinite-horizon valuation without proof.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammainc
from scipy.stats import gamma

from ..contracts.funding_rule import BasisFundingRule
from ..model import Arguments, state
from ..observations.cell_laguerre import gamma_cell_integrals


@dataclass(frozen=True)
class FundingTransition:
    matrix: np.ndarray
    states: np.ndarray
    edges: tuple
    maximum_negative_mass: float
    maximum_repair_l1: float
    maximum_mass_error: float
    carry: float
    numeraire: str


@dataclass(frozen=True)
class RuleValuation:
    transition: FundingTransition
    basis: np.ndarray
    payment_rates: np.ndarray
    bellman_residual: float
    anchor_change: float
    iterations: int
    status: str
    rule: BasisFundingRule
    gain_residual: float = 0.0
    notes: str = "Finite variance-cell approximation; terminal-anchor stability is empirical, not a uniqueness or continuum theorem."

    def cell(self, v):
        x = state(v)
        i, j = [
            min(np.searchsorted(g, y, side="right") - 1, len(g) - 2)
            for g, y in zip(self.transition.edges, x)
        ]
        return i + (len(self.transition.edges[0]) - 1) * j

    def mark(self, S, v):
        if not np.isfinite(S) or S <= 0:
            raise ValueError("Positive spot required")
        return float(S * self.basis[self.cell(v)])

    def funding_rate(self, v, annualized=False):
        # State-cell model uses cell average state for the rate rule.
        f = float(self.payment_rates[self.cell(v)])
        return f / self.rule.interval if annualized else f


def funding_transition(
    engine, rule, counts=(4, 4), repair_tolerance=0.02, max_entries=5_000_000
):
    if (
        not isinstance(rule, BasisFundingRule)
        or len(counts) != 2
        or min(counts) < 2
        or repair_tolerance < 0
    ):
        raise ValueError("Invalid funding transition controls")
    P = engine.params
    stock = rule.settlement == "linear"
    args = Arguments(z=1 if stock else 0, omega=1)
    engine._check(args, rule.interval, (P.factor1.theta_p, P.factor2.theta_p))
    edges = tuple(
        np.r_[0.0, gamma.ppf(np.arange(1, n) / n, b.k, scale=b.s), np.inf]
        for n, b in zip(counts, engine.bases)
    )
    I = [gamma_cell_integrals(b, g) for b, g in zip(engine.bases, edges)]
    A = np.kron(I[1], I[0])
    L = A / A[0][None, :]
    if A.size + A.shape[1] ** 2 > max_entries:
        raise ValueError("Funding transition storage budget exceeded")
    G = engine.operators(args)[1][0]
    carry = np.exp((P.r - P.q) * rule.interval)
    Y = expm_multiply(rule.interval * G.linear(), A, traceA=rule.interval * G.trace)
    raw = (L.T @ Y / (carry if stock else 1.0)).real
    mass = raw.sum(1)
    neg = np.maximum(-raw, 0).sum(1)
    pos = np.maximum(raw, 0.0)
    z = pos.sum(1)
    if np.any(z <= 0) or not np.isfinite(raw).all():
        raise ValueError("Invalid funding transition mass")
    T = pos / z[:, None]
    change = float(np.max(abs(T - raw).sum(1)))
    if change > repair_tolerance:
        raise ValueError(
            f"Funding transition repair {change:.6g} exceeds tolerance {repair_tolerance:.6g}; refine spectral modes/cells or use an independently verified kernel"
        )
    m = []
    for b, g, i in zip(engine.bases, edges, I):
        m.append(b.s * b.k * np.diff(gammainc(b.k + 1, g / b.s)) / i[0])
    a, b = np.meshgrid(*m, indexing="ij")
    V = np.column_stack([a.ravel(order="F"), b.ravel(order="F")])
    return FundingTransition(
        T,
        V,
        edges,
        float(neg.max()),
        change,
        float(max(abs(mass - 1))),
        float(carry),
        "stock" if stock else "cash",
    )


def funding_update(T, rule, basis):
    """One backward step. The inverse case solves in reciprocal basis.
    The root is monotone with the declared positive feedback and caps (-1,1).
    """
    b = np.asarray(basis, float)
    if b.shape != (len(T.states),) or not np.isfinite(b).all() or np.any(b <= 0):
        raise ValueError("Positive terminal basis required")
    linear = rule.settlement == "linear"
    H = T.carry * (T.matrix @ b) if linear else (T.matrix @ (1 / b)) / T.carry
    # Solve for B (linear) or U=1/B (inverse). Fixed caps bound each root.
    start = rule.notional_at == "start"
    f, g = rule.floor, rule.cap
    if linear:
        lo, hi = (H / (1 + g), H / (1 + f)) if start else (H * (1 - g), H * (1 - f))

        def resid(x):
            r = rule.rate(x, T.states)
            return x * (1 + r) - H if start else x - (1 - r) * H
    else:
        lo, hi = (H / (1 - f), H / (1 - g)) if start else (H * (1 + f), H * (1 + g))

        def resid(x):
            r = rule.rate(1 / x, T.states)
            return x * (1 - r) - H if start else x - (1 + r) * H

    if not np.isfinite([lo, hi]).all() or np.any(lo <= 0):
        raise ValueError("Funding recursion outside finite positive range")
    # Vectorized bisection also handles cap/floor kinks and slope zero.
    for _ in range(54):
        x = (lo + hi) / 2
        right = resid(x) > 0
        hi = np.where(right, x, hi)
        lo = np.where(right, lo, x)
    y = (lo + hi) / 2
    return y if linear else 1 / y


def solve_funding_rule(
    engine,
    rule,
    counts=(4, 4),
    terminal_basis=1.0,
    periods=None,
    max_iterations=2000,
    tolerance=1e-8,
    anchor_pair=(0.7, 1.3),
    repair_tolerance=0.02,
):
    """Finite-horizon recursion if periods supplied; otherwise stationary
    iteration from two distinct anchors. A stationary status requires both
    the Bellman residual and anchor difference below tolerance. Caller chooses
    the terminal boundary; no silent normalization of the solved basis.
    """
    if (
        max_iterations < 1
        or tolerance <= 0
        or len(anchor_pair) != 2
        or min(anchor_pair) <= 0
        or anchor_pair[0] == anchor_pair[1]
        or periods is not None
        and (not isinstance(periods, int) or periods < 1)
    ):
        raise ValueError("Invalid funding iteration controls")
    T = funding_transition(engine, rule, counts, repair_tolerance)
    n = len(T.states)
    b = np.broadcast_to(terminal_basis, (n,)).copy()
    a = np.full(n, anchor_pair[0])
    c = np.full(n, anchor_pair[1])
    limit = max_iterations if periods is None else periods
    change = np.inf
    res = np.inf
    for i in range(1, limit + 1):
        previous = b
        bb = funding_update(T, rule, b)
        a = funding_update(T, rule, a)
        c = funding_update(T, rule, c)
        res = float(np.max(abs(bb - b)))
        change = float(np.max(abs(a - c)))
        b = bb
        if periods is None and max(res, change) <= tolerance:
            break
    res = float(np.max(abs(funding_update(T, rule, b) - b)))
    status = (
        "FINITE_TERMINAL_ANCHOR"
        if periods is not None
        else "FINITE_FIXED_POINT_ANCHOR_STABLE"
        if max(res, change) <= tolerance
        else "TRANSVERSALITY_UNVERIFIED"
    )
    # For a stationary mark, compare actual conditional gain with zero. In a
    # finite recursion the next-date basis is the previous iteration, not b.
    rate = rule.rate(b, T.states)
    next_basis = b if periods is None else previous
    if rule.settlement == "linear":
        H = T.carry * (T.matrix @ next_basis)
        gain = H - b - rate * (H if rule.notional_at == "end" else b)
    else:
        H = (T.matrix @ (1 / next_basis)) / T.carry
        gain = 1 / b - H - rate * (H if rule.notional_at == "end" else 1 / b)
    return RuleValuation(
        T, b, rate, res, change, i, status, rule, float(np.max(abs(gain)))
    )
