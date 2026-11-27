"""Explicit basis-feedback funding convention (payment rate, not annualized).
No new stochastic basis state. The basis is solved as a function of variance
under a supplied rule and transversality/terminal condition. Not a universal
exchange formula; callers must specify actual settlement convention.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BasisFundingRule:
    interval: float
    intercept: tuple  # (constant, v1, v2, sqrt(v1*v2)), per-period units
    slope: float  # positive feedback on F/S-1, per-period units
    floor: float = -0.25
    cap: float = 0.25
    notional_at: str = "start"
    settlement: str = "linear"

    def __post_init__(self):
        a = tuple(self.intercept)
        object.__setattr__(self, "intercept", a)
        if (
            len(a) != 4
            or not np.isfinite(
                [self.interval, *a, self.slope, self.floor, self.cap]
            ).all()
            or self.interval <= 0
            or self.slope < 0
            or not -1 < self.floor <= self.cap < 1
            or self.notional_at not in ("start", "end")
            or self.settlement not in ("linear", "inverse")
        ):
            raise ValueError("Invalid basis-feedback funding rule")

    def rate(self, basis, states):
        v = np.asarray(states, float)
        x = np.asarray(basis, float)
        if (
            v.shape[-1] != 2
            or not np.isfinite(v).all()
            or np.any(v < 0)
            or not np.isfinite(x).all()
            or np.any(x <= 0)
        ):
            raise ValueError(
                "Positive mark/index ratio and nonnegative variances required"
            )
        a, b, c, d = self.intercept
        return np.clip(
            a
            + b * v[..., 0]
            + c * v[..., 1]
            + d * np.sqrt(v[..., 0] * v[..., 1])
            + self.slope * (x - 1),
            self.floor,
            self.cap,
        )


@dataclass(frozen=True)
class FeedbackPerpetual:
    """Price and funding are solved from BasisFundingRule, not free basis loads.
    Finite stationary-cell marks are usable only after the configured numerical
    guard passes (unless require_stable is explicitly disabled for research).
    """

    rule: BasisFundingRule
    multiplier: float = 1.0
    face: float = 1.0
    counts: tuple = (3, 3)
    repair_tolerance: float = 0.02
    tolerance: float = 1e-8
    max_iterations: int = 2000
    require_stable: bool = True

    def __post_init__(self):
        object.__setattr__(self, "counts", tuple(self.counts))
        if (
            not isinstance(self.rule, BasisFundingRule)
            or len(self.counts) != 2
            or min(self.counts) < 2
            or not np.isfinite(
                [self.multiplier, self.face, self.repair_tolerance, self.tolerance]
            ).all()
            or min(self.multiplier, self.face, self.tolerance) <= 0
            or self.repair_tolerance < 0
            or self.max_iterations < 1
        ):
            raise ValueError("Invalid feedback perpetual controls")

    @property
    def inverse(self):
        return self.rule.settlement == "inverse"

    def gain(self, F0, F1, funding=0.0):
        return (
            self.face * (1 / F0 - 1 / F1 - funding)
            if self.inverse
            else self.multiplier * (F1 - F0 - funding)
        )
