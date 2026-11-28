"""Spot Greeks and structural (model-parameter) sensitivities of European options.

References are central differences of the exact Lewis-Fourier price, in spot
for delta and gamma and along natural coordinates for structural
derivatives. Decoupled regimes only, so the reference is exact.
"""

import numpy as np
import pytest

from joint_heston import Engine, PricingEngine
from joint_heston.contracts.options import Option
from validation.scenarios import get

from .references import DECOUPLED, spot_greeks, structural_derivative

CONTRACTS = [(95.0, 0.25, "put"), (105.0, 0.25, "call"), (100.0, 1.0, "put")]

# Natural coordinates that move a decoupled Q price, by index in the 19-vector:
# factor 1 (kappa_q, shape, scale, rho), factor 2 shape, jump intensity, size, mean.
STRUCTURAL = {
    "kappa_q1": 4,
    "shape1": 1,
    "scale1": 2,
    "rho1": 3,
    "shape2": 6,
    "lambda_q": 15,
    "sigma_j": 16,
    "mu_j_q": 17,
}


@pytest.mark.parametrize("name", DECOUPLED)
def test_spot_greeks(run, name):
    s = get(name)
    exact = [spot_greeks(name, T, K, kind) for K, T, kind in CONTRACTS]

    def greeks(pricer):
        return [
            pricer.greeks(Option(K, T, kind), s.spot, s.variance, method="analytic")
            for K, T, kind in CONTRACTS
        ]

    def accuracy(results):
        return {
            f"{g}_error": max(abs(float(r[g]) - e[g]) for r, e in zip(results, exact))
            for g in ("value", "delta", "gamma")
        }

    run(
        greeks,
        setup=lambda: PricingEngine(Engine(s.params, 8)),
        accuracy=accuracy,
        rounds=2,
        scenario=name,
        contracts=len(CONTRACTS),
    )


@pytest.mark.parametrize("name", ["benchmark_decoupled", "big_jumps"])
def test_structural_sensitivities(run, name):
    """Eight natural-coordinate derivatives of one put, each a full matched solve."""
    s = get(name)
    K, T, kind = 100.0, 0.25, "put"
    exact = np.array(
        [structural_derivative(name, T, K, kind, i) for i in STRUCTURAL.values()]
    )

    def sensitivities(pricer):
        return np.array(
            [
                pricer.structural_sensitivity(
                    Option(K, T, kind), s.spot, s.variance, np.eye(19)[i]
                ).derivative
                for i in STRUCTURAL.values()
            ]
        )

    run(
        sensitivities,
        setup=lambda: PricingEngine(Engine(s.params, 8)),
        accuracy=lambda d: {
            "error": np.abs(d - exact).max(),
            "relative_error": (
                np.abs(d - exact) / np.maximum(np.abs(exact), 1e-3)
            ).max(),
        },
        rounds=2,
        scenario=name,
        directions=len(STRUCTURAL),
    )
