"""Configurable isolated-margin ledger, not an implicit exchange convention.
Rates and marks are contractual observations; liquidation only at supplied grid.
"""

from dataclasses import dataclass

import numpy as np

from .perpetuals import LinearPerpetual
from .settlement import AnchoredInversePerpetual


@dataclass(frozen=True)
class MarginTerms:
    initial_margin: float = 0.2
    maintenance_margin: float = 0.1
    liquidation_fee: float = 0.005
    collateral_rate: float = 0.0
    funding_floor: float | None = None  # annualized
    funding_cap: float | None = None
    notional_at: str = "end"

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.initial_margin,
                    self.maintenance_margin,
                    self.liquidation_fee,
                    self.collateral_rate,
                ]
            ).all()
            or not 0 <= self.maintenance_margin <= self.initial_margin <= 1
            or self.liquidation_fee < 0
            or self.notional_at not in ("start", "end")
        ):
            raise ValueError("Invalid margin terms")
        if (
            any(
                x is not None and not np.isfinite(x)
                for x in (self.funding_floor, self.funding_cap)
            )
            or self.funding_floor is not None
            and self.funding_cap is not None
            and self.funding_floor > self.funding_cap
        ):
            raise ValueError("Invalid funding bounds")


@dataclass(frozen=True)
class MarginLedger:
    collateral: np.ndarray
    variation: np.ndarray
    funding: np.ndarray
    fees: np.ndarray
    active: np.ndarray
    liquidation_index: np.ndarray
    terminal_cash_equivalent: np.ndarray
    settlement_currency: str
    notes: str = "Isolated grid margin; no liquidation slippage, cross-margin or insurance-fund assumption. Deficits retained."


def settle_margin(
    contract,
    marks,
    spots,
    times,
    positions,
    collateral,
    terms=MarginTerms(),
    funding_rates=None,
    funding_mask=None,
):
    """Settled variation and funding at each grid end, then maintenance check.
    Inputs can be scenarios x times; collateral is in settlement units (cash or coin).
    funding_rates are annualized rates for the funding period ending at the marked date.
    A funding period starts at the previous funding date (or time zero);
    intermediate margin dates do not shorten the funding accrual interval.
    After liquidation balance accrues interest but no further exposure.
    """
    F = np.asarray(marks, float)
    S = np.asarray(spots, float)
    t = np.asarray(times, float)
    if F.ndim == 1:
        F = F[None, :]
    if S.ndim == 1:
        S = np.broadcast_to(S, F.shape)
    if (
        F.shape != S.shape
        or F.ndim != 2
        or F.shape[1] != len(t)
        or len(t) < 2
        or t[0] != 0
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(F).all()
        or not np.isfinite(S).all()
        or not np.isfinite(t).all()
        or np.any(F <= 0)
        or np.any(S <= 0)
    ):
        raise ValueError("Invalid margin paths")
    n, m = F.shape
    pos = np.broadcast_to(positions, (n,))
    initial = np.broadcast_to(collateral, (n,))
    inv = isinstance(contract, AnchoredInversePerpetual)
    if not inv and not isinstance(contract, LinearPerpetual):
        raise TypeError("Anchored linear or inverse contract required")
    notion = contract.face / F if inv else contract.multiplier * F
    req = abs(pos) * notion[:, 0] * terms.initial_margin
    if (
        not np.isfinite(pos).all()
        or not np.isfinite(initial).all()
        or np.any(initial < req)
    ):
        raise ValueError("Insufficient or invalid initial collateral")
    r = (
        np.zeros((n, m - 1))
        if funding_rates is None
        else np.broadcast_to(funding_rates, (n, m - 1))
    )
    mask = (
        np.ones(m - 1, bool) if funding_mask is None else np.asarray(funding_mask, bool)
    )
    if mask.shape != (m - 1,) or not np.isfinite(r).all():
        raise ValueError("Invalid funding schedule")
    last_funding = 0
    B = np.zeros((n, m))
    B[:, 0] = initial
    V = np.zeros_like(B)
    D = np.zeros_like(B)
    fee = np.zeros_like(B)
    active = np.ones((n, m), bool)
    liq = np.full(n, -1, int)
    for j, dt in enumerate(np.diff(t), 1):
        live = active[:, j - 1]
        V[:, j] = (
            live
            * pos
            * (
                contract.face * (1 / F[:, j - 1] - 1 / F[:, j])
                if inv
                else contract.multiplier * (F[:, j] - F[:, j - 1])
            )
        )
        rate = np.clip(
            r[:, j - 1],
            terms.funding_floor if terms.funding_floor is not None else -np.inf,
            terms.funding_cap if terms.funding_cap is not None else np.inf,
        )
        if mask[j - 1]:
            D[:, j] = (
                live
                * pos
                * rate
                * (t[j] - t[last_funding])
                * notion[:, j if terms.notional_at == "end" else last_funding]
            )
            last_funding = j
        B[:, j] = B[:, j - 1] * np.exp(terms.collateral_rate * dt) + V[:, j] - D[:, j]
        hit = (
            live
            & (abs(pos) > 0)
            & (B[:, j] < abs(pos) * notion[:, j] * terms.maintenance_margin)
        )
        fee[:, j] = hit * abs(pos) * notion[:, j] * terms.liquidation_fee
        B[:, j] -= fee[:, j]
        active[:, j] = live & ~hit
        liq[hit] = j
    return MarginLedger(
        B,
        V,
        D,
        fee,
        active,
        liq,
        B[:, -1] * S[:, -1] if inv else B[:, -1],
        "coin" if inv else "cash",
    )
