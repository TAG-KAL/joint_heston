"""Illustrative five-fixing Asian; no market calibration. Independent simulation
with Euler time bias; not a certified continuum comparison.
"""

from time import perf_counter

import numpy as np

from joint_heston import *


def run():
    P = benchmark()
    v = (0.028, 0.018)
    c = ArithmeticAsian(100, (0.02, 0.04, 0.06, 0.08, 0.1), "put")
    S = 100
    for n, m in [(3, 24), (5, 40), (6, 48)]:
        p = PricingEngine(
            Engine(P, n), log_modes=m, log_scale=6, quad_nodes=96, jump_nodes=32
        )
        for method in ["homogeneous", "accumulator"] if n == 3 else ["homogeneous"]:
            t = perf_counter()
            z = p.price(c, S, v, asian_method=method, accumulator_nodes=32)
            print(
                "Asian",
                n,
                m,
                method,
                "value",
                z,
                "seconds",
                perf_counter() - t,
                flush=True,
            )
    for steps in (50, 100):
        paths = simulate_states(
            P, S, v, 0.1, paths=50000, steps=steps, measure="Q", seed=13
        )
        idx = [round(t / 0.1 * steps) for t in c.monitoring]
        y = np.exp(-P.r * 0.1) * np.maximum(
            100 - paths.spot[:, idx] @ np.asarray(c.weights), 0.0
        )
        print(
            "MC steps",
            steps,
            "value",
            y.mean(),
            "SE",
            y.std(ddof=1) / np.sqrt(len(y)),
            flush=True,
        )


if __name__ == "__main__":
    run()
