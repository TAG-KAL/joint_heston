from dataclasses import dataclass

import numpy as np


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
