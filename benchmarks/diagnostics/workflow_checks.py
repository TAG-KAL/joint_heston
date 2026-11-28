"""Small reproducible v0.6 workflow; not a continuum accuracy benchmark."""

import numpy as np

from joint_heston import *


def main():
    P = benchmark()
    v = (0.028, 0.018)
    pr = PricingEngine(
        Engine(P, 3), log_modes=12, log_scale=8, quad_nodes=64, jump_nodes=24
    )
    a = solve_obstacle(
        pr,
        American(100, 0.1, "put"),
        100,
        v,
        steps=8,
        collocation_points=31,
        refine=True,
    )
    print(
        "Constrained exercise:",
        a.value,
        "sampled violation",
        a.sampled_obstacle_violation,
        "time change",
        a.time_refinement_change,
    )
    c = ArithmeticAsian(100, (0.05, 0.1), "put", weights=(0.5, 0.5))
    print("Two-fixing Asian:", pr.price(c, 100, v), "status", pr.last_path.status)
    f = GuardedGridFilter(
        Engine(P, 3),
        counts=(7, 7),
        include=v,
        substeps=2,
        return_points=101,
        return_extent=0.8,
        max_entries=4_000_000,
        max_mass_loss=0.05,
    )
    h = f.run([0.01, -0.02], 0.025, f.initial(v))
    print(
        "Grid filter:",
        h.status,
        "predictive exit",
        max(x.predictive_variance_exit for x in h.diagnostics),
        "worst row",
        max(x.worst_row_variance_exit for x in h.diagnostics),
    )
    q = Quote(Option(100, 0.1), 100, v, 3.0, 0.3)
    fq = Quote(LinearPerpetual((0, 0.08, -0.04)), 100, v, 0.05, 0.1, "funding")
    data = MarketData(
        returns=(0.01, -0.01),
        durations=(0.03, 0.03),
        initial_variance=v,
        concurrent_quotes={0: (q, fq)},
    )
    cal = JointCalibration(
        P,
        data,
        n=3,
        pricing_settings={
            "log_modes": 8,
            "log_scale": 8.0,
            "quad_nodes": 48,
            "jump_nodes": 16,
        },
        filter_settings={"log_modes": 8, "log_scale": 12.0, "jump_nodes": 16},
    )
    curv = cal.curvature(free=("log_kappa_q1",), method="analytic")
    print("Joint gradient", curv.gradient, "Hessian", curv.matrix)
    legs = [
        MarginLeg(LinearPerpetual(), 1.0, "cash"),
        MarginLeg(AnchoredInversePerpetual(face=100), -1.0, "coin"),
    ]
    marks = np.array([[100, 100], [70, 70], [50, 50]], float)
    ledger = settle_cross_margin(
        legs,
        [Wallet("cash", 35), Wallet("coin", 0.15, 0.1)],
        marks,
        [0, 0.1, 0.2],
        {"cash": 1, "coin": marks[:, 0]},
    )
    print("Shared collateral equity", ledger.equity)
    report = cal.verify(
        configurations=({"n": 4}, {"n": 5}),
        policy=ValidationPolicy(residual_tolerance=1e-8, log_evidence_tolerance=1e-8),
    )
    print("Independent fit-resolution checks:", report.status)


if __name__ == "__main__":
    main()
