"""Compare spectral and Monte Carlo prices for a five-fixing Asian put.

The simulation uses Euler time steps. Its standard error measures sampling
uncertainty at the chosen step count.
"""

from time import perf_counter

import numpy as np

from joint_heston import (
    ArithmeticAsian,
    Engine,
    PricingEngine,
    benchmark,
    simulate_states,
)


def run():
    model = benchmark()
    initial_variance = (0.028, 0.018)
    contract = ArithmeticAsian(100, (0.02, 0.04, 0.06, 0.08, 0.1), "put")
    spot = 100
    for variance_modes, log_modes in ((3, 24), (5, 40), (6, 48)):
        pricer = PricingEngine(
            Engine(model, variance_modes),
            log_modes=log_modes,
            log_scale=6,
            quad_nodes=96,
            jump_nodes=32,
        )
        methods = (
            ("homogeneous", "accumulator") if variance_modes == 3 else ("homogeneous",)
        )
        for method in methods:
            started = perf_counter()
            price = pricer.price(
                contract,
                spot,
                initial_variance,
                asian_method=method,
                accumulator_nodes=32,
            )
            elapsed = perf_counter() - started
            print(
                "Asian",
                variance_modes,
                log_modes,
                method,
                "value",
                price,
                "seconds",
                elapsed,
                flush=True,
            )

    for steps in (50, 100):
        paths = simulate_states(
            model,
            spot,
            initial_variance,
            contract.maturity,
            paths=50_000,
            steps=steps,
            measure="Q",
            seed=13,
        )
        fixing_indices = [
            round(time / contract.maturity * steps) for time in contract.monitoring
        ]
        average_spot = paths.spot[:, fixing_indices] @ np.asarray(contract.weights)
        discounted_payoffs = np.exp(-model.r * contract.maturity) * np.maximum(
            contract.strike - average_spot, 0.0
        )
        standard_error = discounted_payoffs.std(ddof=1) / np.sqrt(
            len(discounted_payoffs)
        )
        print(
            "MC steps",
            steps,
            "value",
            discounted_payoffs.mean(),
            "SE",
            standard_error,
            flush=True,
        )


if __name__ == "__main__":
    run()
