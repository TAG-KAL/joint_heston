"""Matched finite workloads. Set BLAS thread counts before starting Python."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from joint_heston import (
    Arguments,
    DirectReturnFilter,
    Engine,
    JointCalibration,
    LinearPerpetual,
    MarketData,
    Option,
    Quote,
    benchmark,
)

V = (0.028, 0.018)
PRICING = {"log_modes": 8, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}
FILTER = {"log_modes": 8, "log_scale": 12.0, "jump_nodes": 16}
FREE = ("log_shape1", "log_scale2", "log_kappa_q1", "log_lambda_q")


def joint():
    option = Quote(Option(100, 0.1), 100, V, 3.0, 0.3)
    funding = Quote(LinearPerpetual((0, 0.08, -0.04)), 100, V, 0.05, 0.1, "funding")
    data = MarketData(
        returns=(0.01, -0.01),
        durations=(0.03, 0.03),
        quotes=(option,),
        concurrent_quotes={0: (option, funding)},
        quote_covariances={0: np.array([[0.09, 0.003], [0.003, 0.01]])},
    )
    return JointCalibration(
        benchmark(), data, n=3, pricing_settings=PRICING, filter_settings=FILTER
    )


def objective():
    result = joint().evaluate()
    return (
        result.loss,
        result.residuals,
        result.log_evidence,
        result.history.filtered,
        result.history.smoothed,
    )


def hessian(cal):
    result = cal.curvature(free=FREE[:3], method="analytic")
    return result.gradient, result.matrix


def surface():
    quotes = tuple(
        Quote(Option(k, 0.1, "put"), 100, V, max(k - 100, 0) + 2, 1.0)
        for k in range(85, 116, 5)
    )
    return hessian(
        JointCalibration(
            benchmark(), MarketData(quotes=quotes), n=3, pricing_settings=PRICING
        )
    )


def density():
    engine = Engine(benchmark(), 16, density_nodes=32)
    return [
        engine.evaluate(Arguments(z=0.05j * j, omega=0.2 * j), 0.1, V).value
        for j in range(1, 5)
    ]


def kernel(n, m):
    f = DirectReturnFilter(
        Engine(benchmark(), n), log_modes=m, log_scale=12, jump_nodes=24
    )
    return (f.kernel(0.025),)


def measure(cases, repeats, output=None):
    if repeats < 1:
        raise ValueError("At least one timing required")
    arrays = {}
    for name, run in cases.items():
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            result = run()
            samples.append(perf_counter() - start)
        if output:
            arrays[name] = np.concatenate([np.ravel(a) for a in result])
        print(
            json.dumps(
                {"workload": name, "seconds": samples, "median": median(samples)}
            ),
            flush=True,
        )
    if output:
        np.savez(output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", help="Optional NPZ of full numerical results")
    args = parser.parse_args()
    measure(
        {
            "objective": objective,
            "jacobian": lambda: joint().analytic_jacobian(free=FREE),
            "joint_hessian": lambda: hessian(joint()),
            "surface_hessian": surface,
            "density": density,
            "kernel_n6": lambda: kernel(6, 20),
        },
        args.repeats,
        args.output,
    )


if __name__ == "__main__":
    main()
