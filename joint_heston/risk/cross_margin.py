"""Common-path cross-margin scenarios and nonlinear candidate selection.
No use of a linear gains matrix after endogenous liquidation.
"""

from dataclasses import dataclass, replace

import numpy as np

from ..contracts.cross_margin import settle_cross_margin
from ..contracts.funding_rule import FeedbackPerpetual
from ..contracts.quanto import QuantoPerpetual
from ..contracts.settlement import PeriodicFunding
from ..core import simulate_states


@dataclass(frozen=True)
class CrossMarginRisk:
    ledger: object
    gains: np.ndarray
    mean: float
    standard_error: float
    expected_shortfall: float
    liquidation_probability: float
    deficit_probability: float


def scenario_marks_rates(
    pricer, legs, paths, funding_mask=None, mode="model_continuous", funding_rates=None
):
    P = pricer.params
    S, V, t = paths.spot, paths.variance, paths.times
    n, T = S.shape
    L = len(legs)
    marks = np.empty((n, T, L))
    rates = np.zeros((n, T - 1, L))
    mask = (
        np.ones((T - 1, L), bool)
        if funding_mask is None
        else np.asarray(funding_mask, bool)
    )
    if mask.shape != (T - 1, L):
        raise ValueError("Invalid funding mask")
    for j, l in enumerate(legs):
        c = l.contract
        if isinstance(c, FeedbackPerpetual):
            sol = pricer.feedback_solution(c)
            ids = np.array([sol.cell(v) for v in V.reshape(-1, 2)]).reshape(n, T)
            marks[:, :, j] = S * sol.basis[ids]
            if mode == "fair_periodic":
                if c.rule.notional_at != l.terms.notional_at:
                    raise ValueError("Feedback funding notional convention mismatch")
                start = 0
                for i, yes in enumerate(mask[:, j]):
                    if yes:
                        if not np.isclose(
                            t[i + 1] - t[start], c.rule.interval, atol=1e-12, rtol=1e-9
                        ):
                            raise ValueError("Feedback funding interval mismatch")
                        rates[:, i, j] = (
                            sol.payment_rates[ids[:, start]] / c.rule.interval
                        )
                        start = i + 1
            elif mode != "observed":
                raise ValueError(
                    "Feedback perpetual requires periodic or observed funding"
                )
            continue
        base = c.contract if isinstance(c, QuantoPerpetual) else c
        z0, z1, z2 = base.basis
        marks[:, :, j] = S * np.exp(z0 + V @ np.array([z1, z2]))
        f = base.funding_coefficients(P)
        a, b = V[:, :-1, 0], V[:, :-1, 1]
        if mode == "model_continuous":
            if not mask[:, j].all() or l.terms.notional_at != "start":
                raise ValueError(
                    "Continuous funding requires every interval and start notional"
                )
            rates[:, :, j] = f[0] + f[1] * a + f[2] * b + f[3] * np.sqrt(a * b)
            if isinstance(c, QuantoPerpetual):
                c.fx.validate(P)
                h = -c.fx.volatility * np.asarray(c.fx.correlations)
                sig = P.arr("sigma")
                rates[:, :, j] += (h[0] + z1 * h[1] * sig[0]) * np.sqrt(a) + (
                    h[2] + z2 * h[3] * sig[1]
                ) * np.sqrt(b)
        elif mode == "fair_periodic":
            if isinstance(c, QuantoPerpetual):
                raise NotImplementedError(
                    "Supply venue/quanto periodic rates explicitly"
                )
            start = 0
            for i, yes in enumerate(mask[:, j]):
                if yes:
                    rates[:, i, j] = pricer.batch(
                        PeriodicFunding(c, t[i + 1] - t[start], l.terms.notional_at),
                        S[:, start],
                        V[:, start],
                    )
                    start = i + 1
        elif mode != "observed":
            raise ValueError("Unknown funding convention")
    if mode == "observed":
        if funding_rates is None:
            raise ValueError("Supply observed funding rates")
        rates = np.broadcast_to(funding_rates, rates.shape)
    return marks, rates, mask


def cross_margin_risk(
    legs,
    wallets,
    marks,
    times,
    conversion,
    funding_rates=None,
    funding_mask=None,
    base_currency="cash",
    liquidation="all",
    financing_rate=0.0,
    confidence=0.95,
    policy=None,
):
    if not 0 < confidence < 1 or not np.isfinite(financing_rate):
        raise ValueError("Invalid risk settings")
    L = settle_cross_margin(
        legs,
        wallets,
        marks,
        times,
        conversion,
        funding_rates,
        funding_mask,
        base_currency,
        liquidation,
        policy,
    )
    g = L.terminal_cash_equivalent - L.equity[:, 0] * np.exp(financing_rate * times[-1])
    loss = np.sort(-g)[::-1]
    mass = (1 - confidence) * len(loss)
    k = min(int(np.floor(mass)), len(loss) - 1)
    es = (loss[:k].sum() + (mass - k) * loss[k]) / mass
    return CrossMarginRisk(
        L,
        g,
        float(g.mean()),
        float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("nan"),
        float(es),
        float(L.liquidated.mean()),
        float((L.deficit > 0).mean()),
    )


@dataclass(frozen=True)
class CandidateResult:
    positions: tuple
    objective: float
    mean: float
    expected_shortfall: float
    liquidation_probability: float
    feasible: bool
    reason: str = ""


def select_cross_margin(
    legs,
    wallets,
    candidates,
    marks,
    times,
    conversion,
    funding_rates=None,
    funding_mask=None,
    risk_aversion=1.0,
    max_liquidation=0.05,
    max_es=None,
    turnover_costs=None,
    **kwargs,
):
    """Evaluate an explicit finite position set on shared paths; this remains
    nonlinear under liquidation. No global optimality outside the candidate set.
    Turnover costs are base-currency per contract, charged from base collateral
    at inception, so they also affect feasibility and liquidation.
    """
    legs = tuple(legs)
    wallets = tuple(wallets)
    x = np.asarray(candidates, float)
    L = len(legs)
    tc = np.zeros(L) if turnover_costs is None else np.asarray(turnover_costs, float)
    base = kwargs.get("base_currency", "cash")
    if (
        x.ndim != 2
        or x.shape[1] != L
        or not np.isfinite(x).all()
        or tc.shape != (L,)
        or np.any(tc < 0)
        or not np.isfinite(tc).all()
        or risk_aversion < 0
        or not 0 <= max_liquidation <= 1
    ):
        raise ValueError("Invalid candidate optimization")
    rows = []
    for p in x:
        cost = float(tc @ abs(p - np.array([l.position for l in legs])))
        ws = tuple(
            replace(w, units=w.units - cost)
            if w.currency == base and w.units >= cost
            else w
            for w in wallets
        )
        if cost > next(w.units for w in wallets if w.currency == base):
            rows.append(
                CandidateResult(
                    tuple(p),
                    -np.inf,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                    "Insufficient cash for turnover",
                )
            )
            continue
        try:
            R = cross_margin_risk(
                [replace(l, position=float(z)) for l, z in zip(legs, p)],
                ws,
                marks,
                times,
                conversion,
                funding_rates,
                funding_mask,
                **kwargs,
            )
        except ValueError as e:
            if "Insufficient eligible initial" not in str(e):
                raise
            rows.append(
                CandidateResult(
                    tuple(p), -np.inf, np.nan, np.nan, np.nan, False, str(e)
                )
            )
            continue
        # Adjust for the inception transaction cost relative to original capital.
        cost_T = cost * np.exp(kwargs.get("financing_rate", 0.0) * times[-1])
        mean = R.mean - cost_T
        es = R.expected_shortfall + cost_T
        ok = R.liquidation_probability <= max_liquidation and (
            max_es is None or es <= max_es
        )
        rows.append(
            CandidateResult(
                tuple(p),
                mean - risk_aversion * es,
                mean,
                es,
                R.liquidation_probability,
                ok,
                "" if ok else "Risk constraints exceeded",
            )
        )
    good = [r for r in rows if r.feasible]
    return (max(good, key=lambda r: r.objective) if good else None), tuple(rows)


@dataclass(frozen=True)
class CrossMarginScenarios:
    paths: object
    marks: np.ndarray
    funding_rates: np.ndarray
    funding_mask: np.ndarray
    conversion: dict
    risk: CrossMarginRisk


def cross_margin_scenarios(
    pricer,
    legs,
    wallets,
    S,
    v,
    horizon,
    paths=2048,
    steps=64,
    seed=0,
    measure="P",
    times=None,
    conversion=None,
    base_currency="cash",
    underlying_currency=None,
    funding_mode="model_continuous",
    funding_mask=None,
    funding_rates=None,
    liquidation="all",
    confidence=0.95,
    policy=None,
):
    """One common state simulation, multiple settlement currencies. Set
    underlying_currency explicitly to convert native coin at the simulated
    spot. Other FX paths must be supplied; no uncalibrated FX process is
    silently introduced. Reuse output marks/rates/conversion for candidate
    selection with exactly the same paths and random shocks.
    """
    legs = tuple(legs)
    wallets = tuple(wallets)
    sc = simulate_states(
        pricer.params, S, v, horizon, paths, steps, measure, seed, times=times
    )
    fx = dict(conversion or {})
    fx.setdefault(base_currency, 1.0)
    if underlying_currency is not None:
        if underlying_currency == base_currency or underlying_currency in fx:
            raise ValueError("Choose one explicit underlying conversion convention")
        fx[underlying_currency] = sc.spot
    F, r, mask = scenario_marks_rates(
        pricer, legs, sc, funding_mask, funding_mode, funding_rates
    )
    R = cross_margin_risk(
        legs,
        wallets,
        F,
        sc.times,
        fx,
        r,
        mask,
        base_currency,
        liquidation,
        pricer.params.r,
        confidence,
        policy,
    )
    return CrossMarginScenarios(sc, F, r, mask, fx, R)
