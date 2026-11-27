"""Typed market observations. Durations are year fractions, returns are logarithmic.
Concurrent quotes at index i are observed after return i. A quote's v is ignored
in that case: valuation integrates the actual filtered state approximation.
"""

from dataclasses import dataclass, field

import numpy as np

from ..estimation import Quote
from ..model import state


@dataclass(frozen=True)
class MarketData:
    returns: tuple = ()
    durations: tuple = ()
    initial_variance: tuple | None = None
    quotes: tuple = ()
    concurrent_quotes: dict = field(default_factory=dict)
    quote_covariances: dict = field(default_factory=dict)
    static_covariance: object = None

    def __post_init__(self):
        r = np.asarray(self.returns, float)
        dt = np.asarray(self.durations, float)
        if r.ndim != 1 or not np.isfinite(r).all():
            raise ValueError("Returns must be finite vector")
        if len(r):
            dt = np.broadcast_to(dt, r.shape)
        if dt.shape != r.shape or np.any(dt <= 0) or not np.isfinite(dt).all():
            raise ValueError("Positive year fractions required")
        if self.initial_variance is not None:
            state(self.initial_variance)
        if not len(r) and not len(self.quotes):
            raise ValueError("No observations")
        if any(not isinstance(q, Quote) for q in self.quotes):
            raise TypeError("Expected Quote objects")
        concurrent = {int(i): tuple(qs) for i, qs in self.concurrent_quotes.items()}
        if any(
            i < 0 or i >= len(r) or not qs or any(not isinstance(q, Quote) for q in qs)
            for i, qs in concurrent.items()
        ):
            raise ValueError("Invalid concurrent quote index or records")
        if any(i not in concurrent for i in self.quote_covariances):
            raise ValueError("Covariance has no corresponding quote group")
        object.__setattr__(self, "returns", tuple(r))
        object.__setattr__(self, "durations", tuple(dt))
        object.__setattr__(self, "quotes", tuple(self.quotes))
        object.__setattr__(self, "concurrent_quotes", concurrent)

    @classmethod
    def from_spots(cls, spots, durations, **kwargs):
        S = np.asarray(spots, float)
        if S.ndim != 1 or len(S) < 2 or np.any(S <= 0) or not np.isfinite(S).all():
            raise ValueError("Positive spot history required")
        return cls(tuple(np.diff(np.log(S))), durations, **kwargs)
