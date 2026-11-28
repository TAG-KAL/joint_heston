from dataclasses import dataclass
from operator import index

import numpy as np

_SECONDS_PER_YEAR = 365 * 24 * 60 * 60
_BINARY_EXPIRY_SECONDS = 15 * 60
_BINARY_CLOSE_SECONDS = range(_BINARY_EXPIRY_SECONDS - 59, _BINARY_EXPIRY_SECONDS + 1)


@dataclass(frozen=True)
class BinaryAsian:
    """15-minute cash binary on the 60 one-second closes ending at expiry."""

    strike: float
    cash: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite([self.strike, self.cash]).all()
            or min(self.strike, self.cash) <= 0
        ):
            raise ValueError("Strike and cash payout must be finite and positive")

    @property
    def maturity(self):
        return _BINARY_EXPIRY_SECONDS / _SECONDS_PER_YEAR

    @property
    def monitoring(self):
        return tuple(t / _SECONDS_PER_YEAR for t in _BINARY_CLOSE_SECONDS)

    def simulation_times(self, steps):
        """Merge the Euler grid with all contractual closes in ACT/365 years."""
        steps = index(steps)
        if steps < 1:
            raise ValueError("At least one simulation step is required")
        seconds = np.arange(steps + 1, dtype=float) * _BINARY_EXPIRY_SECONDS / steps
        return np.union1d(seconds, _BINARY_CLOSE_SECONDS) / _SECONDS_PER_YEAR

    def payoff(self, spot, times):
        """Settle one or more paths using only their observed fixing prices."""
        spot, times = np.asarray(spot, dtype=float), np.asarray(times, dtype=float)
        if (
            times.ndim != 1
            or not len(times)
            or spot.ndim == 0
            or spot.shape[-1] != len(times)
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(
                "Expected increasing observation times matching the final spot axis"
            )
        fixes = np.asarray(self.monitoring)
        # Accept rounding from converting seconds to years in a different order.
        tolerance = 8 * np.spacing(self.maturity)
        columns = np.searchsorted(times, fixes - tolerance)
        if np.any(columns == len(times)) or np.any(
            abs(times[columns] - fixes) > tolerance
        ):
            raise ValueError("Missing one or more final-minute fixing prices")
        prices = spot[..., columns]
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise ValueError("Fixing prices must be finite and positive")
        # Centering first also settles a constant, at-strike path exactly.
        return self.cash * (np.mean(prices - self.strike, axis=-1) > 0)


@dataclass(frozen=True)
class Asian:
    strike: float
    maturity: float
    kind: str = "call"
    average: str = "arithmetic"

    def __post_init__(self):
        if (
            self.strike <= 0
            or self.maturity <= 0
            or self.kind not in ("call", "put")
            or self.average not in ("arithmetic", "geometric")
        ):
            raise ValueError("Invalid Asian")

    def payoff(self, paths):
        avg = (
            paths[:, 1:].mean(1)
            if self.average == "arithmetic"
            else np.exp(np.log(paths[:, 1:]).mean(1))
        )
        return np.maximum((avg - self.strike) * (1 if self.kind == "call" else -1), 0)


@dataclass(frozen=True)
class Lookback:
    strike: float
    maturity: float
    kind: str = "call"

    def __post_init__(self):
        if self.strike <= 0 or self.maturity <= 0 or self.kind not in ("call", "put"):
            raise ValueError("Invalid lookback")

    def payoff(self, paths):
        return (
            np.maximum(paths.max(1) - self.strike, 0)
            if self.kind == "call"
            else np.maximum(self.strike - paths.min(1), 0)
        )
