"""Optional exogenous lognormal FX overlay, distinct from the canonical stock model.
FX is domestic currency per foreign unit; rates deterministic, FX independent of
stock jumps. Correlations refer to (W1,B1,W2,B2) under the foreign pricing measure.
"""

from dataclasses import dataclass

import numpy as np

from .options import Option
from .perpetuals import LinearPerpetual


@dataclass(frozen=True)
class FXOverlay:
    domestic_rate: float
    volatility: float
    correlations: tuple = (0.0, 0.0, 0.0, 0.0)
    conversion: float = 1.0  # fixed domestic per foreign conversion for quanto payout

    def __post_init__(self):
        c = tuple(self.correlations)
        if (
                len(c) != 4
                or not np.isfinite(
            [self.domestic_rate, self.volatility, self.conversion, *c]
        ).all()
                or self.volatility < 0
                or self.conversion <= 0
        ):
            raise ValueError("Invalid FX overlay")
        object.__setattr__(self, "correlations", c)

    def validate(self, P):
        c = np.asarray(self.correlations)
        if c @ np.linalg.solve(P.C, c) >= 1:
            raise ValueError("FX augmented correlation must be positive definite")

    def state_drift_shift(self, P, v):
        self.validate(P)
        u = np.sqrt(np.asarray(v))
        c = np.asarray(self.correlations)
        s = self.volatility
        return -s * np.r_[c[[0, 2]] @ u, c[[1, 3]] * P.arr("sigma") * u]


@dataclass(frozen=True)
class QuantoEuropean:
    option: Option
    fx: FXOverlay

    def __post_init__(self):
        if self.option.exercise or self.option.payoff != "vanilla":
            raise ValueError("Quanto supports European vanilla")

    @property
    def maturity(self):
        return self.option.maturity


@dataclass(frozen=True)
class QuantoPerpetual:
    contract: LinearPerpetual
    fx: FXOverlay

    def mark(self, S, v):
        return self.contract.mark(S, v)

    def funding_rate(self, P, v):
        shift = self.fx.state_drift_shift(P, v)
        return (
                self.contract.funding_rate(P, v)
                + shift[0]
                + np.dot(self.contract.basis[1:], shift[1:])
        )

    def gain(self, F0, F1, funding_cash=0.0):
        return self.fx.conversion * self.contract.gain(F0, F1, funding_cash)
