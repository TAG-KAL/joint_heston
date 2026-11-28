"""Finite funding fixed-point certificates and matched implicit derivatives.
All statements concern the supplied positive stochastic cell matrix, not the
original continuum process. No certificate is inferred from two anchor runs.
"""

from dataclasses import dataclass

import numpy as np

from ..differentiation.second_order import Jet
from .perpetual_rule import funding_update


@dataclass(frozen=True)
class FundingCertificate:
    status: str
    basis_interval: tuple
    contraction: float
    log_residual: float
    log_error_bound: float
    invariant: bool
    unclipped: bool
    repair_l1: float


def certify_funding(solution, interval=None):
    """Banach certificate on an invariant positive basis box, in log norm.
    A constant clipped segment has elasticity one, so no strict contraction
    is claimed if ANY rate can touch a cap on the box. Check endpoints via
    monotonicity of all four start/end linear/inverse updates.
    """
    T, r, b = solution.transition, solution.rule, np.asarray(solution.basis, float)
    if solution.status == "FINITE_TERMINAL_ANCHOR":
        raise ValueError("Stationary funding certificate requires stationary recursion")
    if (
        not np.isfinite(T.matrix).all()
        or np.any(T.matrix < 0)
        or not np.allclose(T.matrix.sum(1), 1, rtol=0, atol=1e-12)
        or np.any(b <= 0)
    ):
        raise ValueError("Positive finite stochastic funding matrix required")
    if interval is None:
        # Global invariant-box search about the finite computed solution.
        trials = [
            (float(b.min() * np.exp(-h)), float(b.max() * np.exp(h)))
            for h in (0.001, 0.01, 0.03, 0.1, 0.2, 0.4, 0.7)
        ]
    else:
        trials = [tuple(map(float, interval))]
    raw = lambda x: (
        r.intercept[0]
        + T.states @ np.array(r.intercept[1:3])
        + r.intercept[3] * np.sqrt(T.states.prod(1))
        + r.slope * (x - 1)
    )
    residual = float(np.max(abs(np.log(funding_update(T, r, b) / b))))
    for lo, hi in trials:
        if not 0 < lo < hi or not np.isfinite([lo, hi]).all():
            raise ValueError("Invalid positive basis box")
        if np.any(b < lo) or np.any(b > hi):
            continue
        lows = funding_update(T, r, np.full(len(b), lo))
        highs = funding_update(T, r, np.full(len(b), hi))
        invariant = bool(np.min(lows) >= lo and np.max(highs) <= hi)
        rl, rh = raw(lo), raw(hi)
        unclipped = bool(np.min(rl) > r.floor and np.max(rh) < r.cap)
        if not invariant or not unclipped or r.slope <= 0:
            continue
        plus = (r.settlement == "linear") == (r.notional_at == "start")
        den = 1 + float(rh.max()) if plus else 1 - float(rl.min())
        q = 1 / (1 + r.slope * lo / den)
        return FundingCertificate(
            "FINITE_BOX_CONTRACTION_CERTIFIED",
            (lo, hi),
            q,
            residual,
            residual / (1 - q),
            True,
            True,
            T.maximum_repair_l1,
        )
    return FundingCertificate(
        "CONTRACTION_UNVERIFIED",
        trials[-1],
        1.0,
        residual,
        np.inf,
        False,
        False,
        T.maximum_repair_l1,
    )


@dataclass(frozen=True)
class FundingSensitivity:
    basis: np.ndarray
    first_x: np.ndarray
    first_y: np.ndarray
    mixed: np.ndarray
    rates: np.ndarray
    rate_x: np.ndarray
    rate_y: np.ndarray
    rate_mixed: np.ndarray
    jacobian_condition: float
    residual: float


def funding_rule_second(
    solution,
    direction_x,
    direction_y=None,
    *,
    matrix=None,
    carry=None,
    states=None,
    kink_tolerance=1e-8,
    residual_tolerance=1e-7,
):
    """Implicit finite fixed-point derivative in 5 rule coordinates
    (intercept[0:4], slope). Optional matrix/carry/states Jets allow composed
    analytic transition perturbations; the caller supplies matched directions.
    Holds the cell assignment fixed. Does not differentiate a cap/floor kink.
    """
    T, r = solution.transition, solution.rule
    b = np.asarray(solution.basis, float)
    n = len(b)
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (5,) or e.shape != (5,) or not np.isfinite([d, e]).all():
        raise ValueError("Five funding rule directions required")
    M = Jet(T.matrix) if matrix is None else matrix
    C = Jet(T.carry) if carry is None else carry
    V = Jet(T.states) if states is None else states
    if (
        not np.allclose(M.v, T.matrix)
        or not np.allclose(C.v, T.carry)
        or not np.allclose(V.v, T.states)
    ):
        raise ValueError("Transition jet must match solved finite transition")
    if solution.status == "FINITE_TERMINAL_ANCHOR":
        raise ValueError("Stationary solution required")
    coef = Jet(np.r_[r.intercept, r.slope], e, d)
    base = np.r_[r.intercept, r.slope]

    def residual(B, coef, M, C, V):
        raw = (
            coef[0]
            + V @ coef[1:3]
            + coef[3] * (V[:, 0] * V[:, 1]).sqrt()
            + coef[4] * (B - 1)
        )
        if np.any(
            np.minimum(abs(raw.v - r.floor), abs(raw.v - r.cap)) <= kink_tolerance
        ):
            raise ValueError("Funding cap/floor kink: derivatives unverified")
        active = (raw.v > r.floor) & (raw.v < r.cap)
        rate = Jet.pack(
            [np.clip(raw.v, r.floor, r.cap), *(a * active for a in raw.a[1:])]
        )
        linear = r.settlement == "linear"
        start = r.notional_at == "start"
        H = C * (M @ B) if linear else (M @ (1 / B)) / C
        gain = (
            H - B - rate * (B if start else H)
            if linear
            else 1 / B - H - rate * (1 / B if start else H)
        )
        return gain, rate

    F, _ = residual(Jet(b), coef, M, C, V)
    err = float(max(abs(F.v)))
    if err > residual_tolerance:
        raise ValueError("Fixed point residual exceeds derivative tolerance")
    J = np.column_stack(
        [
            residual(
                Jet(b, x=x), Jet(base), Jet(T.matrix), Jet(T.carry), Jet(T.states)
            )[0].a[2]
            for x in np.eye(n)
        ]
    )
    cond = float(np.linalg.cond(J))
    if not np.isfinite(cond) or cond > 1e12:
        raise ValueError("Funding fixed point Jacobian singular or ill-conditioned")
    bx = np.linalg.solve(J, -F.a[2])
    by = np.linalg.solve(J, -F.a[1])
    G, _ = residual(Jet(b, by, bx), coef, M, C, V)
    bxy = np.linalg.solve(J, -G.a[3])
    _, rates = residual(Jet(b, by, bx, bxy), coef, M, C, V)
    return FundingSensitivity(
        b, bx, by, bxy, rates.v, rates.a[2], rates.a[1], rates.a[3], cond, err
    )


@dataclass(frozen=True)
class FundingRefinement:
    status: str
    rows: tuple
    maximum_scaled_change: float
    result: object
    notes: str = "Empirical statewise comparisons plus finite invariant-box certificates. No continuum transversality theorem."


def refine_funding(
    params,
    rule,
    states,
    configurations,
    *,
    basis_tolerance=1e-4,
    rate_tolerance=1e-3,
    repair_budget=0.02,
    require_certificate=True,
):
    from ..engine import Engine
    from .perpetual_rule import solve_funding_rule

    cfgs = tuple(configurations)
    V = np.asarray(states, float)
    if (
        len(cfgs) < 3
        or V.ndim != 2
        or V.shape[1] != 2
        or len(V) == 0
        or np.any(V < 0)
        or not np.isfinite(V).all()
        or min(basis_tolerance, rate_tolerance) <= 0
        or not 0 <= repair_budget <= 2
    ):
        raise ValueError(
            "At least three configurations, positive tolerances and nonnegative states required"
        )
    rows = []
    results = []
    good = True
    for config in cfgs:
        opts = dict(config)
        n = opts.pop("n", 8)
        opts.setdefault("repair_tolerance", repair_budget)
        try:
            r = solve_funding_rule(Engine(params, n), rule, **opts)
            c = certify_funding(r)
            b = np.array([r.basis[r.cell(v)] for v in V])
            f = np.array([r.funding_rate(v, True) for v in V])
            ok = (
                r.status == "FINITE_FIXED_POINT_ANCHOR_STABLE"
                and r.transition.maximum_repair_l1 <= repair_budget
                and (
                    not require_certificate
                    or c.status == "FINITE_BOX_CONTRACTION_CERTIFIED"
                )
            )
            rows.append(
                {
                    "n": n,
                    "settings": opts,
                    "basis": b,
                    "annualized_rate": f,
                    "certificate": c,
                    "gain_residual": r.gain_residual,
                    "repair": r.transition.maximum_repair_l1,
                    "passed": bool(ok),
                }
            )
            results.append(r)
            good &= ok
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as ex:
            rows.append({"n": n, "settings": opts, "error": str(ex)})
            return FundingRefinement(
                "CONVERGENCE_UNVERIFIED",
                tuple(rows),
                np.inf,
                results[-1] if results else None,
            )
    ref = rows[-1]
    worst = 0.0
    for x in rows:
        e = max(
            float(np.max(abs(x["basis"] - ref["basis"])) / basis_tolerance),
            float(
                np.max(abs(x["annualized_rate"] - ref["annualized_rate"]))
                / rate_tolerance
            ),
        )
        x["scaled_change"] = e
        worst = max(worst, e)
    return FundingRefinement(
        "REFINEMENT_TOLERANCE_MET" if good and worst <= 1 else "CONVERGENCE_UNVERIFIED",
        tuple(rows),
        worst,
        results[-1],
    )
