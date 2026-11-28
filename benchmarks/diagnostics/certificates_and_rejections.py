"""Reproduce finite-system certificates and unresolved accuracy diagnostics."""

import numpy as np

from joint_heston import (
    American,
    BasisFundingRule,
    CellFilterJet,
    CellLaguerreFilter,
    Engine,
    FilterAccuracyError,
    LinearPerpetual,
    MarginalCellLaguerreFilter,
    MarginLeg,
    PricingEngine,
    Wallet,
    benchmark,
    certify_funding,
    optimize_cross_margin,
    positive_american,
    refine_funding,
    solve_funding_rule,
    solve_lifted_american,
)
from joint_heston.pricing.implicit_obstacle import ComplementarityError


def main():
    p = benchmark()
    v = (0.028, 0.018)
    S = 100.0
    E = Engine(p, 8)
    rule = BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2)
    # Deliberately relaxed repair budget for research demonstration only.
    kw = {"counts": (3, 3), "repair_tolerance": 0.1, "tolerance": 1e-10}
    result = solve_funding_rule(E, rule, **kw)
    c = certify_funding(result)
    print("Funding finite-box certificate:", c, flush=True)
    ref = refine_funding(
        p, rule, [v, (0.02, 0.02)], [dict(n=n, **kw) for n in (6, 8, 10)]
    )
    print("Funding refinement:", ref.status, ref.maximum_scaled_change, flush=True)
    for row in ref.rows:
        print(
            "Funding resolution:",
            row["n"],
            row.get("repair"),
            row.get("scaled_change"),
            row.get("error", ""),
            flush=True,
        )
    # State-conditional evidence derivative at moving gamma cell edges.
    cs = {
        "counts": (3, 3),
        "log_modes": 8,
        "log_scale": 12,
        "jump_nodes": 16,
        "return_points": 41,
        "max_predictive_repair": 2,
        "max_conditioned_repair": 2,
    }
    f = CellLaguerreFilter(Engine(p, 3), **cs)
    d, e = np.eye(19)[[1, 2]]
    j = CellFilterJet(f, d, e)
    r = j.run([0.01, -0.02], 0.025, j.initial(v))
    print(
        "Moving cell loglik, mixed:",
        r.log_likelihood.v,
        r.log_likelihood.a[3],
        "base error:",
        r.maximum_base_difference,
        flush=True,
    )
    f = MarginalCellLaguerreFilter(
        Engine(p, 5),
        counts=(4, 4),
        log_modes=18,
        log_scale=12,
        jump_nodes=24,
        return_points=101,
        max_predictive_repair=2,
        max_conditioned_repair=2,
    )
    r = f.run([0.01, -0.02], 0.025, f.initial(v))
    print(
        "Marginal reconstruction:",
        r.log_likelihood,
        f.marginal_diagnostics[0.025],
        flush=True,
    )
    f.max_predictive_repair = 0.05
    f.max_conditioned_repair = 0.05
    try:
        f.run([0.01, -0.02], 0.025, f.initial(v))
    except FilterAccuracyError as ex:
        print("Strict marginal filter rejected:", ex, flush=True)
    pr = PricingEngine(
        Engine(p, 3), log_modes=12, log_scale=8, quad_nodes=64, jump_nodes=24
    )
    a = American(100, 0.1, "put")
    for steps in (8, 16):
        try:
            r = solve_lifted_american(
                pr,
                a,
                S,
                v,
                steps=steps,
                collocation_points=11,
                tolerance=2e-4,
                max_exchange=3,
            )
        except ComplementarityError as ex:
            print("Lifted American rejected:", steps, str(ex), flush=True)
            continue
        print(
            "Lifted American:",
            steps,
            r.value,
            r.status,
            "independent holdout:",
            r.holdout_violation,
            "candidate:",
            r.candidate_violation,
            "sample:",
            r.max_sample_violation,
            flush=True,
        )
    kw = {
        "steps": 16,
        "counts": (7, 7),
        "log_points": 161,
        "log_extent": 1.2,
        "variance_tail": 1e-7,
    }
    for exit_payoff in (False, True):
        r = positive_american(pr, a, S, v, exit_payoff=exit_payoff, **kw)
        print("Positive stopping bracket:", exit_payoff, r.lower, r.upper, flush=True)
    legs = [
        MarginLeg(LinearPerpetual(), 0.0, "cash"),
        MarginLeg(LinearPerpetual(), 0.0, "cash"),
    ]
    marks = np.array(
        [[[100, 100], [110, 106]], [[100, 100], [85, 98]], [[100, 100], [120, 103]]]
    )
    r = optimize_cross_margin(
        legs,
        [Wallet("cash", 100)],
        marks,
        [0, 0.1],
        {"cash": 1.0},
        [(-1, 1), (-1, 1)],
        [0.5, 0.5],
        max_evaluations=25,
        max_liquidation=1.0,
    )
    print("Nonlinear margin search:", r.status, r.evaluations, r.best, flush=True)


if __name__ == "__main__":
    main()
