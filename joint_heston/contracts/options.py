"""Immutable contract definitions. Times are years from valuation; monitoring is discrete."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    strike: float
    maturity: float
    kind: str = "call"
    payoff: str = "vanilla"  # vanilla, cash_digital, asset_digital
    cash: float = 1.0
    exercise: tuple = ()  # Bermudan times; empty means European

    def __post_init__(self):
        if (
            not all(map(math.isfinite, (self.strike, self.maturity, self.cash)))
            or self.strike <= 0
            or self.maturity < 0
            or self.cash < 0
        ):
            raise ValueError("Invalid option")
        if self.kind not in ("call", "put") or self.payoff not in (
            "vanilla",
            "cash_digital",
            "asset_digital",
        ):
            raise ValueError("Unknown payoff")
        object.__setattr__(self, "exercise", tuple(self.exercise))
        if tuple(sorted(set(self.exercise))) != self.exercise or any(
            not 0 <= x < self.maturity for x in self.exercise
        ):
            raise ValueError("Exercise dates must be unique and in [0,T)")
        if self.exercise and self.payoff != "vanilla":
            raise ValueError("Early exercise implemented for vanilla only")

    @classmethod
    def american_grid(cls, strike, maturity, kind="put", steps=32):
        if steps < 1:
            raise ValueError("Positive exercise steps required")
        return cls(
            strike,
            maturity,
            kind,
            exercise=tuple(maturity * i / steps for i in range(steps)),
        )


@dataclass(frozen=True)
class Barrier:
    option: Option
    monitoring: tuple
    lower: float | None = None
    upper: float | None = None
    knock: str = "out"
    rebate: float = 0.0  # cash paid at expiry if knocked out, not at hit

    def __post_init__(self):
        object.__setattr__(self, "monitoring", tuple(self.monitoring))
        if (
            not self.monitoring
            or tuple(sorted(set(self.monitoring))) != self.monitoring
            or any(
                not math.isfinite(t) or not 0 <= t <= self.option.maturity
                for t in self.monitoring
            )
        ):
            raise ValueError("Invalid monitoring schedule")
        if self.lower is None and self.upper is None:
            raise ValueError("Specify at least one barrier")
        if any(
            x is not None and (not math.isfinite(x) or x <= 0)
            for x in (self.lower, self.upper)
        ):
            raise ValueError("Invalid barrier")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower >= self.upper
        ):
            raise ValueError("Crossed barriers")
        if (
            self.knock not in ("in", "out")
            or not math.isfinite(self.rebate)
            or self.rebate < 0
        ):
            raise ValueError("Invalid knock or rebate")
        if self.option.exercise or (self.knock == "in" and self.rebate):
            raise NotImplementedError(
                "Early exercise with barriers and knock-in rebates not implemented"
            )


@dataclass(frozen=True)
class Leg:
    contract: object
    quantity: float = 1.0


def barrier_grid(option, steps, lower=None, upper=None, knock="out", rebate=0.0):
    """Grid approximation only, not exact continuous monitoring (especially with jumps)."""
    if steps < 1:
        raise ValueError("Positive monitoring steps required")
    return Barrier(
        option,
        tuple(option.maturity * i / steps for i in range(steps + 1))
        if option.maturity
        else (0.0,),
        lower,
        upper,
        knock,
        rebate,
    )
