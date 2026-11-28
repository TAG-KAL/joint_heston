"""Independent full-truncation Euler path benchmark. Sampling SE excludes time bias."""

from dataclasses import dataclass

import numpy as np

from ..contracts.path import BinaryAsian
from ..core.paths import simulate_states


@dataclass(frozen=True)
class SimulationResult:
    value: float
    standard_error: float
    paths: int
    steps: int


def simulate_paths(P, S, v, T, paths=4096, steps=128, measure="Q", seed=0):
    return simulate_states(P, S, v, T, paths, steps, measure, seed).spot


def price_path(P, contract, S, v, paths=4096, steps=128, seed=0):
    if isinstance(contract, BinaryAsian):
        times = contract.simulation_times(steps)
        scenario = simulate_states(
            P, S, v, contract.maturity, paths, steps, "Q", seed, times=times
        )
        payoff = contract.payoff(scenario.spot, scenario.times)
        steps = len(times) - 1
    else:
        X = simulate_paths(P, S, v, contract.maturity, paths, steps, "Q", seed)
        payoff = contract.payoff(X)
    pay = payoff * np.exp(-P.r * contract.maturity)
    return SimulationResult(
        float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(paths)), paths, steps
    )
