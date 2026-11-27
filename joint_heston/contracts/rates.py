"""Deterministic carry contracts and continuously sampled variance products."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Forward:
    maturity: float
    delivery: float
    multiplier: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite([self.maturity, self.delivery, self.multiplier]).all()
            or self.maturity < 0
            or self.delivery <= 0
            or self.multiplier <= 0
        ):
            raise ValueError("Invalid forward")

    def fair_delivery(self, P, S):
        return S * np.exp((P.r - P.q) * self.maturity)

    def value(self, P, S):
        return self.multiplier * (
            S * np.exp(-P.q * self.maturity)
            - self.delivery * np.exp(-P.r * self.maturity)
        )


@dataclass(frozen=True)
class Futures:
    maturity: float

    def __post_init__(self):
        if not np.isfinite(self.maturity) or self.maturity < 0:
            raise ValueError("Invalid futures maturity")

    def mark(self, P, S):
        return S * np.exp((P.r - P.q) * self.maturity)


@dataclass(frozen=True)
class VarianceSwap:
    maturity: float
    strike: float = 0.0
    notional: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite([self.maturity, self.strike, self.notional]).all()
            or self.maturity <= 0
            or self.strike < 0
            or self.notional <= 0
        ):
            raise ValueError("Invalid variance swap")

    def fair_strike(self, engine, v):
        from ..instruments import variance_swap

        return variance_swap(engine, self.maturity, v)

    def value(self, engine, v):
        return (
            self.notional
            * np.exp(-engine.params.r * self.maturity)
            * (self.fair_strike(engine, v) - self.strike)
        )
