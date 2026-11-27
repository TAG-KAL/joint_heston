"""Explicitly anchored inverse and periodic-funding conventions.
No universal perpetual fair anchor is inferred from no-arbitrage alone.
"""

from dataclasses import dataclass

import numpy as np

from ..model import Arguments, state
from .perpetuals import InversePerpetual, LinearPerpetual


@dataclass(frozen=True)
class AnchoredInversePerpetual:
    """Coin settlement on fixed USD face, underlying coin as tradable numeraire.
    Assumes continuous carry q, reinvested underlying is numeraire, and coin gains
    are credited at payment times. This is not a separate FX/quanto model.
    """

    basis: tuple = (0.0, 0.0, 0.0)
    face: float = 1.0

    def __post_init__(self):
        b = tuple(self.basis)
        if len(b) != 3 or not np.isfinite((*b, self.face)).all() or self.face <= 0:
            raise ValueError("Invalid inverse contract")
        object.__setattr__(self, "basis", b)

    def mark(self, S, v):
        if S <= 0:
            raise ValueError("Positive spot required")
        return S * np.exp(self.basis[0] + np.dot(self.basis[1:], state(v)))

    def funding_coefficients(self, P):
        z = np.asarray(self.basis[1:])
        return np.r_[
            P.r - P.q + z @ P.arr("beta"),
            -P.arr("kappa_q") * z - P.arr("alpha") * z * z,
            -P.b * P.arr("sigma").prod() * z.prod(),
        ]

    def funding_rate(self, P, v):
        a, b = state(v)
        return float(self.funding_coefficients(P) @ np.array([1, a, b, np.sqrt(a * b)]))

    def gain(self, F0, F1, funding_coin=0.0):
        return InversePerpetual(self.face).gain(F0, F1, funding_coin)

    def funding(self, F, rate):
        return InversePerpetual(self.face).funding(F, rate)


@dataclass(frozen=True)
class PeriodicFunding:
    """One payment interval; funding rate fixed at start, cash at end.
    annualized rate times interval on start or end mark. Linear cash numeraire
    or inverse coin numeraire, deterministic rates; no intervening settlements.
    """

    contract: object
    interval: float
    notional_at: str = "end"

    def __post_init__(self):
        if (
            not isinstance(self.contract, (LinearPerpetual, AnchoredInversePerpetual))
            or not np.isfinite(self.interval)
            or self.interval <= 0
            or self.notional_at not in ("start", "end")
        ):
            raise ValueError("Invalid periodic funding terms")

    def expected_notional(self, E, S, v):
        P = E.params
        z0, *z = self.contract.basis
        T = self.interval
        if isinstance(self.contract, LinearPerpetual):
            x = E.evaluate(Arguments(z=1, p=tuple(z), omega=1), T, v).value.real
            return S * np.exp(z0) * x
        # E^Q^S[1/F_T] = E^Q[exp(-z.V_T)]/(S exp(z0) E^Q[e^return])
        x = E.evaluate(Arguments(p=tuple(-a for a in z), omega=1), T, v).value.real
        return x / (S * np.exp(z0 + (P.r - P.q) * T))

    def fair_rate(self, E, S, v):
        F = self.contract.mark(S, v)
        E1 = self.expected_notional(E, S, v)
        T = self.interval
        if isinstance(self.contract, LinearPerpetual):
            base = F
            gain = E1 - F
        else:
            base = 1 / F
            gain = base - E1
        denom = T * (E1 if self.notional_at == "end" else base)
        if not np.isfinite(denom) or denom <= 0:
            raise ValueError("Invalid expected funding notional")
        return gain / denom
