"""Explicit settlement conventions, not unique market-implied perpetual anchors."""

from dataclasses import dataclass

import numpy as np

from ..instruments import implied_funding, perp_price
from ..model import state


@dataclass(frozen=True)
class LinearPerpetual:
    basis: tuple = (0.0, 0.0, 0.0)
    multiplier: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "basis", tuple(self.basis))
        if (
            len(self.basis) != 3
            or not np.isfinite((*self.basis, self.multiplier)).all()
            or self.multiplier <= 0
        ):
            raise ValueError("Invalid perpetual")

    def mark(self, S, v):
        return perp_price(S, v, self.basis)

    def funding_coefficients(self, P):
        return implied_funding(P, self.basis)

    def funding_rate(self, P, v):
        a, b = state(v)
        return float(self.funding_coefficients(P) @ np.array([1, a, b, np.sqrt(a * b)]))

    def gain(self, F0, F1, funding_cash=0.0):
        return self.multiplier * (F1 - F0 - funding_cash)


@dataclass(frozen=True)
class InversePerpetual:
    """Fixed USD contract face; coin-settled long gain and funding on face/F.
    This is a settlement calculator, not a Q pricing or no-arbitrage anchor model.
    """

    face: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.face) or self.face <= 0:
            raise ValueError("Positive face required")

    def gain(self, F0, F1, funding_coin=0.0):
        if min(F0, F1) <= 0:
            raise ValueError("Positive marks required")
        return self.face * (1 / F0 - 1 / F1) - funding_coin

    def funding(self, F, rate):
        if F <= 0:
            raise ValueError("Positive mark required")
        return self.face * rate / F
