"""Margin-aware scenarios on the common physical or risk-neutral state paths."""

from dataclasses import dataclass

import numpy as np

from ..contracts.collateral import MarginTerms, settle_margin
from ..contracts.perpetuals import LinearPerpetual
from ..contracts.settlement import AnchoredInversePerpetual, PeriodicFunding
from ..core import simulate_states


@dataclass(frozen=True)
class MarginScenarios:
    paths: object
    ledger: object
    gains: np.ndarray
    liquidation_probability: float
    expected_gain: float
    gain_standard_error: float
    funding_mode: str
    notes: str = "Fixed position and collateral per path; grid liquidation, Euler sampling and finite funding valuation. Not a linear portfolio payoff when liquidation is enabled."


_DEFAULT_TERMS = MarginTerms(notional_at="start")


def margin_scenarios(
    pricer,
    contract,
    S,
    v,
    horizon,
    position,
    collateral,
    terms=_DEFAULT_TERMS,
    paths=2048,
    steps=64,
    seed=0,
    measure="P",
    funding_mode="model_continuous",
    funding_mask=None,
    funding_rates=None,
    times=None,
):
    P = pricer.params
    if not isinstance(contract, (LinearPerpetual, AnchoredInversePerpetual)):
        raise TypeError("Supported anchored contract required")
    sc = simulate_states(P, S, v, horizon, paths, steps, measure, seed, times=times)
    F = sc.spot * np.exp(
        contract.basis[0] + sc.variance @ np.asarray(contract.basis[1:])
    )
    dt = np.diff(sc.times)
    n = len(dt)
    mask = np.ones(n, bool) if funding_mask is None else np.asarray(funding_mask, bool)
    if mask.shape != (n,):
        raise ValueError("Funding mask shape mismatch")
    if funding_mode == "model_continuous":
        if not mask.all() or terms.notional_at != "start":
            raise ValueError(
                "Continuous-rate approximation requires all dates and start notional"
            )
        r = contract.funding_coefficients(P)
        a, b = sc.variance[:, :-1, 0], sc.variance[:, :-1, 1]
        rates = r[0] + r[1] * a + r[2] * b + r[3] * np.sqrt(a * b)
    elif funding_mode == "fair_periodic":
        rates = np.zeros((paths, n))
        start = 0
        for i, yes in enumerate(mask):
            if yes:
                c = PeriodicFunding(
                    contract, sc.times[i + 1] - sc.times[start], terms.notional_at
                )
                rates[:, i] = pricer.batch(
                    c, sc.spot[:, start], sc.variance[:, start, :]
                )
                start = i + 1
    elif funding_mode == "observed":
        if funding_rates is None:
            raise ValueError("Supply observed funding rates")
        rates = funding_rates
    else:
        raise ValueError("Invalid funding convention")
    L = settle_margin(
        contract, F, sc.spot, sc.times, position, collateral, terms, rates, mask
    )
    initial = (
        collateral * S if isinstance(contract, AnchoredInversePerpetual) else collateral
    )
    g = L.terminal_cash_equivalent - initial * np.exp(P.r * horizon)
    return MarginScenarios(
        sc,
        L,
        g,
        float(np.mean(L.liquidation_index >= 0)),
        float(np.mean(g)),
        float(np.std(g, ddof=1) / np.sqrt(len(g))),
        funding_mode,
    )
