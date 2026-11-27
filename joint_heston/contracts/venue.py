"""Explicit venue-configurable risk rules. No venue rule is inferred.
Rates are fractions of reporting-currency gross notional, not percentages.
Tier methods, offset groups, FX spreads, and liquidation lot sizes are supplied
by the caller; these are accounting rules, not risk-neutral price restrictions.
"""

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarginTier:
    upper: float  # final tier must end at infinity
    initial: float
    maintenance: float

    def __post_init__(self):
        if (
            np.isnan(self.upper)
            or self.upper <= 0
            or not np.isfinite([self.initial, self.maintenance]).all()
            or not 0 <= self.maintenance <= self.initial <= 1
        ):
            raise ValueError("Invalid margin tier")


@dataclass(frozen=True)
class TierSchedule:
    tiers: tuple
    method: str = "progressive"

    def __post_init__(self):
        t = tuple(self.tiers)
        object.__setattr__(self, "tiers", t)
        if (
            not t
            or self.method not in ("progressive", "flat")
            or not np.isposinf(t[-1].upper)
            or any(
                a.upper >= b.upper
                or a.initial > b.initial
                or a.maintenance > b.maintenance
                for a, b in itertools.pairwise(t)
            )
        ):
            raise ValueError(
                "Increasing tier bounds/rates and unbounded last tier required"
            )

    def requirements(self, notional):
        x = np.asarray(notional, float)
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Nonnegative finite gross notional required")
        I = np.zeros_like(x)
        M = np.zeros_like(x)
        lo = 0.0
        for t in self.tiers:
            if self.method == "progressive":
                q = np.maximum(0.0, np.minimum(x, t.upper) - lo)
            else:
                q = np.where((x > lo) & (x <= t.upper), x, 0.0)
            I += t.initial * q
            M += t.maintenance * q
            lo = t.upper
        return I, M


@dataclass(frozen=True)
class NettingGroup:
    legs: tuple
    credit: float  # fraction of the smaller long/short margin requirement

    def __post_init__(self):
        ids = tuple(self.legs)
        object.__setattr__(self, "legs", ids)
        if (
            len(ids) < 2
            or len(set(ids)) != len(ids)
            or any(not isinstance(i, (int, np.integer)) or i < 0 for i in ids)
            or not np.isfinite(self.credit)
            or not 0 <= self.credit <= 1
        ):
            raise ValueError("Invalid explicit netting group")


@dataclass(frozen=True)
class FXSweep:
    spreads: dict  # (donor currency, debtor currency) -> fractional conversion cost
    donor_priority: tuple = ()

    def __post_init__(self):
        p = dict(self.spreads)
        object.__setattr__(self, "spreads", p)
        if any(
            not isinstance(k, tuple)
            or len(k) != 2
            or k[0] == k[1]
            or not np.isfinite(v)
            or not 0 <= v < 1
            for k, v in p.items()
        ) or len(set(self.donor_priority)) != len(self.donor_priority):
            raise ValueError("Invalid explicit FX conversion pairs/spreads")

    def apply(self, balances, fx, currencies):
        """In-place debt repayment from positive native balances; return native
        transfers and spread expense in base currency. No borrowing to convert.
        """
        before = balances.copy()
        fx = np.asarray(fx)
        order = tuple(self.donor_priority) + tuple(
            c for c in currencies if c not in self.donor_priority
        )
        if any(c not in currencies for c in order) or any(
            c not in currencies for pair in self.spreads for c in pair
        ):
            raise ValueError("FX policy references unknown wallet")
        cost = 0.0
        for j, debtor in enumerate(currencies):
            if balances[j] >= 0:
                continue
            for donor in order:
                if (donor, debtor) not in self.spreads:
                    continue
                i = currencies.index(donor)
                spread = self.spreads[(donor, debtor)]
                if balances[i] <= 0:
                    continue
                paid = min(balances[i] * fx[i], -balances[j] * fx[j] / (1 - spread))
                balances[i] -= paid / fx[i]
                balances[j] += paid * (1 - spread) / fx[j]
                cost += paid * spread
                if balances[j] >= -1e-12:
                    break
        return balances - before, float(cost)


@dataclass(frozen=True)
class VenueMarginPolicy:
    tiers: tuple = ()  # None for legacy flat per-leg MarginTerms
    netting: tuple = ()
    lot_sizes: tuple = ()
    fx_sweep: FXSweep | None = None
    max_lots: int = 10000

    def validate(self, legs, currencies):
        n = len(legs)
        if self.tiers and (
            len(self.tiers) != n
            or any(
                t is not None and not isinstance(t, TierSchedule) for t in self.tiers
            )
        ):
            raise ValueError("One tier schedule or None per leg required")
        if self.lot_sizes and (
            len(self.lot_sizes) != n
            or not np.isfinite(self.lot_sizes).all()
            or min(self.lot_sizes) <= 0
        ):
            raise ValueError("Positive liquidation lot per leg required")
        ids = [i for g in self.netting for i in g.legs]
        if len(ids) != len(set(ids)) or any(i >= n for i in ids) or self.max_lots < 1:
            raise ValueError(
                "Disjoint netting groups and positive liquidation budget required"
            )
        if self.fx_sweep is not None and any(
            c not in currencies for pair in self.fx_sweep.spreads for c in pair
        ):
            raise ValueError("FX rule references unknown wallet")

    def requirements(self, positions, notional, legs):
        pos = np.asarray(positions, float)
        gross = abs(pos) * np.asarray(notional, float)
        I = np.empty_like(gross)
        M = np.empty_like(gross)
        for j, l in enumerate(legs):
            t = self.tiers[j] if self.tiers else None
            if t is None:
                I[..., j] = gross[..., j] * l.terms.initial_margin
                M[..., j] = gross[..., j] * l.terms.maintenance_margin
            else:
                I[..., j], M[..., j] = t.requirements(gross[..., j])
        a = I.sum(axis=-1)
        b = M.sum(axis=-1)
        for g in self.netting:
            j = list(g.legs)
            p = pos[..., j]
            i = I[..., j]
            m = M[..., j]
            a -= g.credit * np.minimum(
                np.sum(i * (p > 0), axis=-1), np.sum(i * (p < 0), axis=-1)
            )
            b -= g.credit * np.minimum(
                np.sum(m * (p > 0), axis=-1), np.sum(m * (p < 0), axis=-1)
            )
        return a, b


@dataclass(frozen=True)
class FundingSchedule:
    payment_times: tuple
    rates: tuple
    rate_kind: str = "period"  # quoted payment rate vs annualized rate

    def __post_init__(self):
        t = tuple(self.payment_times)
        r = tuple(self.rates)
        object.__setattr__(self, "payment_times", t)
        object.__setattr__(self, "rates", r)
        if (
            not t
            or len(t) != len(r)
            or not np.isfinite(t + r).all()
            or t[0] <= 0
            or any(a >= b for a, b in itertools.pairwise(t))
            or self.rate_kind not in ("period", "annualized")
        ):
            raise ValueError("Invalid funding payment schedule")

    def on_grid(self, times):
        t = np.asarray(times, float)
        if (
            t.ndim != 1
            or len(t) < 2
            or t[0] != 0
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Strictly increasing grid from zero required")
        rate = np.zeros(len(t) - 1)
        mask = np.zeros(len(t) - 1, bool)
        last = 0.0
        for time, r in zip(self.payment_times, self.rates):
            hits = np.flatnonzero(np.isclose(t, time, atol=1e-12, rtol=1e-12))
            if len(hits) != 1 or hits[0] == 0:
                raise ValueError("Funding payment missing from settlement grid")
            j = hits[0] - 1
            rate[j] = r / (time - last) if self.rate_kind == "period" else r
            mask[j] = True
            last = time
        return rate, mask
