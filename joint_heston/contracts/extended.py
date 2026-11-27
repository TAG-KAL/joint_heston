"""Explicit continuous exercise and discrete path-payoff contracts."""

from dataclasses import dataclass

import numpy as np


def schedule(t, zero=False):
    t = tuple(t)
    if (
        not t
        or not np.isfinite(t).all()
        or t[0] < 0
        or t[-1] <= 0
        or tuple(sorted(set(t))) != t
        or zero
        and (len(t) < 2 or t[0] != 0)
    ):
        raise ValueError("Invalid observation schedule")
    return t


@dataclass(frozen=True)
class American:
    strike: float
    maturity: float
    kind: str = "put"

    def __post_init__(self):
        if (
            not np.isfinite([self.strike, self.maturity]).all()
            or self.strike <= 0
            or self.maturity < 0
            or self.kind not in ("call", "put")
        ):
            raise ValueError("Invalid American option")


@dataclass(frozen=True)
class ArithmeticAsian:
    strike: float
    monitoring: tuple
    kind: str = "call"
    weights: tuple = ()
    accrued: float = 0.0

    def __post_init__(self):
        t = schedule(self.monitoring)
        w = tuple(self.weights) if self.weights else tuple(np.ones(len(t)) / len(t))
        if (
            len(t) != len(w)
            or not np.isfinite([self.strike, self.accrued, *w]).all()
            or self.strike <= 0
            or self.accrued < 0
            or min(w) < 0
            or sum(w) > 1 + 1e-12
            or self.kind not in ("call", "put")
        ):
            raise ValueError("Invalid Asian inputs")
        object.__setattr__(self, "monitoring", t)
        object.__setattr__(self, "weights", w)

    @property
    def maturity(self):
        return self.monitoring[-1]


@dataclass(frozen=True)
class DiscreteLookback:
    strike: float
    monitoring: tuple
    kind: str = "call"
    past_extreme: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "monitoring", schedule(self.monitoring))
        if (
            not np.isfinite(self.strike)
            or self.strike <= 0
            or self.kind not in ("call", "put")
            or self.past_extreme is not None
            and (not np.isfinite(self.past_extreme) or self.past_extreme <= 0)
        ):
            raise ValueError("Invalid lookback")

    @property
    def maturity(self):
        return self.monitoring[-1]


@dataclass(frozen=True)
class DiscreteVariance:
    monitoring: tuple
    strike: float = 0.0
    kind: str = "swap"
    notional: float = 1.0
    accrued: float = 0.0
    annualization: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "monitoring", schedule(self.monitoring, True))
        if (
            not np.isfinite([self.strike, self.notional, self.accrued]).all()
            or self.strike < 0
            or self.notional <= 0
            or self.accrued < 0
            or self.kind not in ("swap", "call", "put")
            or self.annualization is not None
            and (not np.isfinite(self.annualization) or self.annualization <= 0)
        ):
            raise ValueError("Invalid variance contract")

    @property
    def maturity(self):
        return self.monitoring[-1]

    @property
    def denominator(self):
        return self.annualization or self.maturity


@dataclass(frozen=True)
class VarianceOption:
    maturity: float
    strike: float
    kind: str = "call"
    notional: float = 1.0
    accrued: float = 0.0
    annualization: float | None = None

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.maturity, self.strike, self.notional, self.accrued]
            ).all()
            or self.maturity <= 0
            or self.strike < 0
            or self.notional <= 0
            or self.accrued < 0
            or self.kind not in ("call", "put")
            or self.annualization is not None
            and (not np.isfinite(self.annualization) or self.annualization <= 0)
        ):
            raise ValueError("Invalid variance option")

    @property
    def denominator(self):
        return self.annualization or self.maturity


@dataclass(frozen=True)
class ContinuousLookback:
    strike: float
    maturity: float
    kind: str = "call"
    past_extreme: float | None = None

    def __post_init__(self):
        if (
            not np.isfinite([self.strike, self.maturity]).all()
            or self.strike <= 0
            or self.maturity <= 0
            or self.kind not in ("call", "put")
            or self.past_extreme is not None
            and (not np.isfinite(self.past_extreme) or self.past_extreme <= 0)
        ):
            raise ValueError("Invalid continuous lookback")


@dataclass(frozen=True)
class ContinuousAsian:
    strike: float
    maturity: float
    kind: str = "call"
    average_start: float = 0.0
    accrued: float = 0.0
    remaining_weight: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.strike,
                    self.maturity,
                    self.average_start,
                    self.accrued,
                    self.remaining_weight,
                ]
            ).all()
            or self.strike <= 0
            or not 0 <= self.average_start < self.maturity
            or self.kind not in ("call", "put")
            or self.accrued < 0
            or not 0 <= self.remaining_weight <= 1
        ):
            raise ValueError("Invalid continuous Asian")
