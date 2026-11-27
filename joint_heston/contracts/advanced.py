"""Exercise/payoff definitions for direct multi-time propagation."""

from dataclasses import dataclass

import numpy as np

from .options import Option


@dataclass(frozen=True)
class Chooser:
    strike: float
    choice: float
    maturity: float

    def __post_init__(self):
        if (
            not np.isfinite([self.strike, self.choice, self.maturity]).all()
            or self.strike <= 0
            or not 0 <= self.choice <= self.maturity
        ):
            raise ValueError("Invalid chooser")


@dataclass(frozen=True)
class Compound:
    underlying: Option
    exercise: float
    strike: float
    kind: str = "call"

    def __post_init__(self):
        if (
            self.underlying.exercise
            or self.underlying.payoff != "vanilla"
            or not np.isfinite([self.exercise, self.strike]).all()
            or not 0 <= self.exercise < self.underlying.maturity
            or self.strike <= 0
            or self.kind not in ("call", "put")
        ):
            raise ValueError("Invalid compound option")


@dataclass(frozen=True)
class GeometricAsian:
    strike: float
    monitoring: tuple
    kind: str = "call"
    weights: tuple = ()

    def __post_init__(self):
        t = tuple(self.monitoring)
        w = (
            tuple(self.weights)
            if self.weights
            else tuple(np.ones(len(t)) / len(t))
            if t
            else ()
        )
        if (
            not t
            or len(w) != len(t)
            or not np.isfinite([self.strike, *t, *w]).all()
            or self.strike <= 0
            or t[0] < 0
            or t[-1] <= 0
            or tuple(sorted(set(t))) != t
            or min(w) < 0
            or not np.isclose(sum(w), 1)
            or self.kind not in ("call", "put")
        ):
            raise ValueError("Invalid geometric monitoring or weights")
        object.__setattr__(self, "monitoring", t)
        object.__setattr__(self, "weights", w)

    @property
    def maturity(self):
        return self.monitoring[-1]
