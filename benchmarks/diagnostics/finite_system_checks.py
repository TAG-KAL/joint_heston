"""Reproducible small finite-system diagnostics; not a market calibration."""

import numpy as np

from joint_heston import *


def main():
    P = benchmark()
    v = (0.028, 0.018)
    S = 100
    pr = PricingEngine(
        Engine(P, 3), log_modes=12, log_scale=8, quad_nodes=64, jump_nodes=24
    )
    a = American(100, 0.1, "put")
    for steps in (8, 16, 32):
        z = solve_implicit_obstacle(
            pr, a, S, v, steps=steps, collocation_points=13, tolerance=1e-4
        )
        print("implicit American", steps, z)
    print(
        "positive stopping",
        positive_american(
            pr,
            a,
            S,
            v,
            steps=32,
            counts=(9, 9),
            log_extent=1.2,
            log_points=241,
            variance_tail=1e-7,
        ),
    )
    for n in (3, 5, 8):
        f = CellLaguerreFilter(
            Engine(P, n),
            counts=(4, 4),
            log_modes=18,
            log_scale=12,
            jump_nodes=24,
            return_points=101,
            max_predictive_repair=2,
            max_conditioned_repair=2,
        )
        h = f.run([0.01, -0.02], 0.025, f.initial(v))
        print("cell filter research-only", n, h.log_likelihood, h.diagnostics)
    rule = BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2, notional_at="start")
    c = FeedbackPerpetual(rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-7)
    pp = PricingEngine(Engine(P, 8))
    r = pp.feedback_solution(c)
    print("feedback rule", r)
    print(
        "mark and annualized funding",
        pp.price(c, S, v),
        pp.price(c, S, v, quantity="funding"),
    )
    c = VarianceOption(0.08, 0.06, "put")
    d, e = np.eye(19)[[17, 16]]
    print(
        "variance option",
        pr.price(c, S, v, accumulator_nodes=16),
        pr.structural_second(c, S, v, d, e, accumulator_nodes=16),
    )
    legs = [
        MarginLeg(
            LinearPerpetual(),
            1.0,
            "cash",
            MarginTerms(0.2, 0.1, 0, notional_at="start"),
        )
    ]
    policy = VenueMarginPolicy(lot_sizes=(0.1,))
    L = settle_cross_margin(
        legs,
        [Wallet("cash", 22)],
        np.array([[100], [86], [100]]),
        [0, 0.1, 0.2],
        {"cash": 1.0},
        liquidation="fractional",
        policy=policy,
    )
    print("partial liquidation", L.open_positions, L.equity)


if __name__ == "__main__":
    main()
