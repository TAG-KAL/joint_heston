"""Independent full-truncation Euler path benchmark. Sampling SE excludes time bias."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    value: float
    standard_error: float
    paths: int
    steps: int


def simulate_paths(P, S, v, T, paths=4096, steps=128, measure="Q", seed=0):
    from ..core.paths import simulate_states

    return simulate_states(P, S, v, T, paths, steps, measure, seed).spot


def price_path(P, contract, S, v, paths=4096, steps=128, seed=0):
    X = simulate_paths(P, S, v, contract.maturity, paths, steps, "Q", seed)
    pay = contract.payoff(X) * np.exp(-P.r * contract.maturity)
    return SimulationResult(
        float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(paths)), paths, steps
    )
