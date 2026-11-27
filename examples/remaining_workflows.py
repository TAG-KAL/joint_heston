"""Reproducible v0.5 numerical example. Illustrative model, no market dataset."""

import time

import numpy as np

from joint_heston import *
from joint_heston.differentiation.structural import from_natural, natural_vector


def main():
    P = benchmark()
    v = (0.028, 0.018)
    E = Engine(P, 3, 10)
    settings = {"log_modes": 16, "log_scale": 8, "quad_nodes": 100, "jump_nodes": 40}
    pr = PricingEngine(E, **settings)
    A = Arguments(z=3j, omega=0.4, xi=0.1)
    d, e = np.eye(19)[[1, 2]]
    r = E.second(A, 0.04, v, d, e)
    x = natural_vector(P)
    h = 2e-6
    pp = Engine(from_natural(P, x + h * e), 3, 10)
    pm = Engine(from_natural(P, x - h * e), 3, 10)
    fd = (
        pp.sensitivity(A, 0.04, v, direction=d).derivative
        - pm.sensitivity(A, 0.04, v, direction=d).derivative
    ) / (2 * h)
    print("INTERMEDIATE DENSITY SECOND ORDER:", r)
    print("second derivative comparison absolute difference", abs(r.mixed - fd))
    t = time.perf_counter()
    H = Engine(P, 2).hessian(Arguments(z=3j, omega=1), 0.04, v)
    print(
        "all-19 structural Hessian shape",
        H["hessian"].shape,
        "finite",
        np.isfinite(H["hessian"]).all(),
        "seconds",
        time.perf_counter() - t,
    )
    print(
        "AMERICAN", refine_american(pr, American(100, 0.1, "put"), 100, v, penalty=150)
    )
    print("ASIAN convergence (variance modes fixed at 3)")
    c = ArithmeticAsian(100, (0.05, 0.1), "put")
    for m, n in [(20, 24), (32, 48), (40, 64)]:
        t = time.perf_counter()
        p = PricingEngine(
            Engine(P, 3), log_modes=m, log_scale=8, quad_nodes=160, jump_nodes=64
        )
        print(m, n, p.price(c, 100, v, accumulator_nodes=n), time.perf_counter() - t)
    paths = simulate_states(
        P, 100, v, 0.1, paths=100000, steps=40, measure="Q", seed=123
    )
    y = np.exp(-P.r * 0.1) * np.maximum(
        100 - (paths.spot[:, 20] + paths.spot[:, -1]) / 2, 0
    )
    print(
        "MC Asian",
        float(y.mean()),
        "sampling SE",
        float(y.std(ddof=1) / np.sqrt(len(y))),
        "Euler time bias not included",
    )
    print(
        "DISCRETE VARIANCE SWAP",
        pr.price(DiscreteVariance((0, 0.05, 0.1), 0.06), 100, v),
    )
    for n in (16, 32, 64):
        print(
            "CONTINUOUS VARIANCE PUT",
            n,
            pr.price(VarianceOption(0.1, 0.06, "put"), 100, v, accumulator_nodes=n),
        )
    print(
        "CONTINUOUS LOOKBACK PUT",
        pr.price(
            ContinuousLookback(100, 0.05, "put"),
            100,
            v,
            nodes=8,
            barrier_modes=16,
            barrier_nodes=80,
        ),
    )
    o = Option(100, 0.1, "call")
    fx = FXOverlay(0.05, 0.15, (0.2, 0, 0.1, 0), 1.2)
    print("QUANTO", pr.price(QuantoEuropean(o, fx), 100, v))
    print("EUROPEAN STATE GREEKS", pr.greeks(o, 101, v))
    q = MarketData(quotes=(Quote(o, 101, v, 4.0, 0.1),))
    ca = JointCalibration(P, q, n=3, pricing_settings=settings)
    print("OBSERVED HESSIAN", ca.curvature(free=("log_kappa_q1", "log_lambda_q")))
    f = PositiveReturnFilter(
        E, log_modes=16, return_extent=0.8, return_points=241, max_repair=0.25
    )
    try:
        f.kernel(0.04)
    except ValueError as exc:
        print("SPECTRAL POSITIVITY GUARD", exc)
    f.max_repair = 1.0
    h = f.run([0.01, -0.02, 0.005], 0.04, f.initial(v))
    print("EXPLICIT RELAXED REPAIR (diagnostic only)", h.diagnostics[0])
    g = PositiveGridFilter(
        E,
        return_extent=0.8,
        return_points=161,
        shock_nodes=7,
        substeps=2,
        max_mass_loss=0.02,
    )
    h = g.run([0.01, -0.02, 0.005], 0.04, g.initial(v))
    print("POSITIVE GRID", h.diagnostics[0])
    print("means", h.filtered_means, "smoothed", h.smoothed_means)
    r = margin_scenarios(
        pr,
        LinearPerpetual((0.001, 0.08, -0.04)),
        100,
        v,
        0.1,
        1,
        25,
        terms=MarginTerms(notional_at="start"),
        paths=4096,
        steps=32,
        seed=42,
    )
    print(
        "MARGIN SCENARIOS",
        r.liquidation_probability,
        r.expected_gain,
        r.gain_standard_error,
    )
    print(
        "All examples are finite research approximations. No market calibration or production speed certification."
    )


if __name__ == "__main__":
    main()
