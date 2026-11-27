"""Explicit shared-wallet cross-margin accounting.
All variation/funding is credited in the specified settlement currency. FX
conversion marks and collateral rules are external contractual inputs, not
new equity factors. Gross margin, no unprovided risk offsets. Liquidations
are at the supplied grid, either all legs or priority-based full-leg closes.
"""

from dataclasses import dataclass

import numpy as np

from .collateral import MarginTerms
from .funding_rule import FeedbackPerpetual
from .perpetuals import LinearPerpetual
from .quanto import QuantoPerpetual
from .settlement import AnchoredInversePerpetual


@dataclass(frozen=True)
class Wallet:
    currency: str
    units: float
    haircut: float = 0.0
    credit_rate: float = 0.0
    debit_rate: float = 0.0

    def __post_init__(self):
        if (
            not self.currency
            or not np.isfinite(
                [self.units, self.haircut, self.credit_rate, self.debit_rate]
            ).all()
            or self.units < 0
            or not 0 <= self.haircut < 1
        ):
            raise ValueError("Invalid initial collateral wallet")


_DEFAULT_TERMS = MarginTerms(notional_at="start")


@dataclass(frozen=True)
class MarginLeg:
    contract: object
    position: float
    currency: str
    terms: MarginTerms = _DEFAULT_TERMS
    liquidation_slippage: float = 0.0
    priority: int = 0

    def __post_init__(self):
        if (
            not isinstance(
                self.contract,
                (
                    LinearPerpetual,
                    AnchoredInversePerpetual,
                    QuantoPerpetual,
                    FeedbackPerpetual,
                ),
            )
            or not self.currency
            or not np.isfinite([self.position, self.liquidation_slippage]).all()
            or self.liquidation_slippage < 0
        ):
            raise ValueError("Invalid cross-margin leg")
        if self.terms.collateral_rate != 0:
            raise ValueError(
                "Cross-margin interest belongs to Wallet, not per-leg margin terms"
            )

    def notional(self, F):
        c = self.contract
        if (
            isinstance(c, AnchoredInversePerpetual)
            or isinstance(c, FeedbackPerpetual)
            and c.inverse
        ):
            return c.face / F
        if isinstance(c, QuantoPerpetual):
            return c.fx.conversion * c.contract.multiplier * F
        return c.multiplier * F

    def variation(self, F0, F1):
        c = self.contract
        if (
            isinstance(c, AnchoredInversePerpetual)
            or isinstance(c, FeedbackPerpetual)
            and c.inverse
        ):
            return c.face * (1 / F0 - 1 / F1)
        if isinstance(c, QuantoPerpetual):
            return c.fx.conversion * c.contract.multiplier * (F1 - F0)
        return c.multiplier * (F1 - F0)


@dataclass(frozen=True)
class CrossMarginLedger:
    currencies: tuple
    balances: np.ndarray  # scenario,time,currency
    equity: np.ndarray  # base currency, no haircuts
    eligible_equity: np.ndarray  # base currency, haircuts on credits only
    initial_requirement: np.ndarray
    maintenance_requirement: np.ndarray
    variation: np.ndarray  # scenario,time,leg, in native settlement units
    funding: np.ndarray
    liquidation_costs: np.ndarray
    open_positions: np.ndarray
    liquidation_index: np.ndarray  # scenario,leg; -1 for never
    base_currency: str
    fx_costs: np.ndarray | None = None
    fx_transfers: np.ndarray | None = None
    closed_quantity: np.ndarray | None = None

    @property
    def terminal_cash_equivalent(self):
        return self.equity[:, -1]

    @property
    def liquidated(self):
        return np.any(self.liquidation_index >= 0, axis=1)

    @property
    def deficit(self):
        return np.maximum(-self.terminal_cash_equivalent, 0.0)


def settle_cross_margin(
    legs,
    wallets,
    marks,
    times,
    conversion,
    funding_rates=None,
    funding_mask=None,
    base_currency="cash",
    liquidation="all",
    policy=None,
):
    """Input marks: scenario x time x leg. Conversion maps currency -> units
    of base per native unit at every mark date. Annual funding rates indexed by
    period end, masks per leg; interest uses native-wallet credit/debit rate.
    No implicit FX trading or rehypothecation: negative balances remain native
    liabilities even if total cross-currency equity is positive.
    Priority liquidation closes a full leg at a time, charges slippage and fee,
    and stops if the remaining gross maintenance requirement is met. No insurance
    fund, continuous liquidation or partial position size is assumed.
    """
    legs = tuple(legs)
    wallets = tuple(wallets)
    t = np.asarray(times, float)
    F = np.asarray(marks, float)
    if (
        not legs
        or not wallets
        or liquidation not in ("all", "priority", "fractional")
        or t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid cross-margin inputs")
    if F.ndim == 2:
        F = F[None, :, :]
    if (
        F.ndim != 3
        or F.shape[1:] != (len(t), len(legs))
        or not np.isfinite(F).all()
        or np.any(F <= 0)
    ):
        raise ValueError("Positive common-path marks required")
    n, T, L = F.shape
    currencies = tuple(w.currency for w in wallets)
    C = len(currencies)
    if (
        len(set(currencies)) != C
        or base_currency not in currencies
        or any(x.currency not in currencies for x in legs)
    ):
        raise ValueError(
            "Every settlement currency must have a wallet; include the base wallet"
        )
    from .venue import VenueMarginPolicy

    if policy is not None:
        if not isinstance(policy, VenueMarginPolicy):
            raise ValueError("Explicit VenueMarginPolicy required")
        policy.validate(legs, currencies)
    if liquidation == "fractional" and (policy is None or not policy.lot_sizes):
        raise ValueError("Fractional liquidation requires explicit lot sizes")
    if set(conversion) != set(currencies):
        raise ValueError("Supply all currency conversion paths explicitly")
    FX = np.stack(
        [np.broadcast_to(np.asarray(conversion[c], float), (n, T)) for c in currencies],
        axis=-1,
    )
    if (
        np.any(FX <= 0)
        or not np.isfinite(FX).all()
        or not np.allclose(FX[:, :, currencies.index(base_currency)], 1.0)
    ):
        raise ValueError("Positive FX conversion, unit base conversion required")
    ids = np.array([currencies.index(x.currency) for x in legs])
    r = (
        np.zeros((n, T - 1, L))
        if funding_rates is None
        else np.broadcast_to(np.asarray(funding_rates, float), (n, T - 1, L))
    )
    mask = (
        np.ones((T - 1, L), bool)
        if funding_mask is None
        else np.asarray(funding_mask, bool)
    )
    if mask.shape != (T - 1, L) or not np.isfinite(r).all():
        raise ValueError("Invalid funding schedules")
    notion = np.stack([l.notional(F[:, :, j]) for j, l in enumerate(legs)], axis=-1)
    Nbase = notion * FX[:, :, ids]
    initial = np.array([l.terms.initial_margin for l in legs])
    maint = np.array([l.terms.maintenance_margin for l in legs])
    fees = np.array([l.terms.liquidation_fee + l.liquidation_slippage for l in legs])
    haircut = np.array([w.haircut for w in wallets])
    credit = np.array([w.credit_rate for w in wallets])
    debit = np.array([w.debit_rate for w in wallets])
    bal = np.zeros((n, T, C))
    bal[:, 0] = [w.units for w in wallets]
    eq = np.zeros((n, T))
    eligible = np.zeros_like(eq)
    ir = np.zeros_like(eq)
    mr = np.zeros_like(eq)
    pos = np.zeros((n, T, L))
    pos[:, 0] = [l.position for l in legs]
    variation = np.zeros_like(pos)
    fund = np.zeros_like(pos)
    cost = np.zeros_like(pos)
    liq = np.full((n, L), -1, int)
    last = np.zeros(L, int)
    fx_costs = np.zeros((n, T))
    fx_transfers = np.zeros_like(bal)
    closed = np.zeros_like(pos)

    def sweep(i, rows=None):
        if policy is None or policy.fx_sweep is None:
            return
        for row in range(n) if rows is None else rows:
            tr, fee = policy.fx_sweep.apply(bal[row, i], FX[row, i], currencies)
            fx_transfers[row, i] += tr
            fx_costs[row, i] += fee

    def update(i):
        eq[:, i] = (bal[:, i] * FX[:, i]).sum(1)
        eligible[:, i] = (
            (bal[:, i] - np.maximum(bal[:, i], 0) * haircut) * FX[:, i]
        ).sum(1)
        gross = np.abs(pos[:, i]) * Nbase[:, i]
        if policy is None:
            ir[:, i] = gross @ initial
            mr[:, i] = gross @ maint
        else:
            ir[:, i], mr[:, i] = policy.requirements(pos[:, i], Nbase[:, i], legs)

    def candidate(row, i, j, q):
        pp = pos[row, i].copy()
        pp[j] -= np.sign(pp[j]) * q
        bb = bal[row, i].copy()
        bb[ids[j]] -= q * notion[row, i, j] * fees[j]
        if policy.fx_sweep is not None:
            policy.fx_sweep.apply(bb, FX[row, i], currencies)
        e = float(((bb - np.maximum(bb, 0) * haircut) * FX[row, i]).sum())
        req = policy.requirements(pp, Nbase[row, i], legs)[1]
        return e >= req - 1e-12

    update(0)
    if np.any(eligible[:, 0] + 1e-12 < ir[:, 0]):
        raise ValueError("Insufficient eligible initial cross collateral")
    priorities = sorted(range(L), key=lambda j: (legs[j].priority, j))
    for i, dt in enumerate(np.diff(t), 1):
        pos[:, i] = pos[:, i - 1]
        old = bal[:, i - 1]
        bal[:, i] = old * np.exp(np.where(old >= 0, credit, debit) * dt)
        for j, l in enumerate(legs):
            p = pos[:, i, j]
            variation[:, i, j] = p * l.variation(F[:, i - 1, j], F[:, i, j])
            if mask[i - 1, j]:
                rate = np.clip(
                    r[:, i - 1, j],
                    l.terms.funding_floor
                    if l.terms.funding_floor is not None
                    else -np.inf,
                    l.terms.funding_cap if l.terms.funding_cap is not None else np.inf,
                )
                fund[:, i, j] = (
                    p
                    * rate
                    * (t[i] - t[last[j]])
                    * notion[:, i if l.terms.notional_at == "end" else last[j], j]
                )
                last[j] = i
            bal[:, i, ids[j]] += variation[:, i, j] - fund[:, i, j]
        sweep(i)
        update(i)
        breached = (eligible[:, i] < mr[:, i]) & np.any(pos[:, i] != 0, axis=1)
        for j in priorities:
            close = breached & (pos[:, i, j] != 0)
            if not np.any(close):
                continue
            rows = np.flatnonzero(close)
            qty = np.abs(pos[rows, i, j])
            if liquidation == "fractional":
                lot = policy.lot_sizes[j]
                for h, row in enumerate(rows):
                    total = qty[h]
                    lots = int(np.ceil(total / lot))
                    if lots > policy.max_lots:
                        raise ValueError(
                            "Fractional liquidation lot-search budget exceeded"
                        )
                    # Search ascending permitted close sizes; no monotonicity
                    # assumption across tier cliffs, hedge credits or FX costs.
                    for k in range(1, lots + 1):
                        q = min(k * lot, total)
                        if candidate(row, i, j, q):
                            qty[h] = q
                            break
            closed[rows, i, j] = qty
            cost[rows, i, j] = qty * notion[rows, i, j] * fees[j]
            bal[rows, i, ids[j]] -= cost[rows, i, j]
            pos[rows, i, j] -= np.sign(pos[rows, i, j]) * qty
            liq[rows, j] = np.where(liq[rows, j] < 0, i, liq[rows, j])
            sweep(i, rows)
            update(i)
            if liquidation in ("priority", "fractional"):
                breached = (eligible[:, i] < mr[:, i] - 1e-12) & np.any(
                    pos[:, i] != 0, axis=1
                )
    if not np.isfinite([bal.min(), bal.max(), eq.min(), eq.max()]).all():
        raise FloatingPointError("Nonfinite cross-margin ledger")
    return CrossMarginLedger(
        currencies,
        bal,
        eq,
        eligible,
        ir,
        mr,
        variation,
        fund,
        cost,
        pos,
        liq,
        base_currency,
        fx_costs,
        fx_transfers,
        closed,
    )
