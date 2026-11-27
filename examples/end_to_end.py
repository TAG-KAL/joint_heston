"""Small, deterministic demonstration of the integrated research workflow.
All observations are synthetic; no performance/identification claim for markets.
"""

from dataclasses import replace

import numpy as np

from joint_heston import *


def main():
    p = benchmark()
    v = (0.028, 0.018)
    S = 100.0
    cfg = {"log_modes": 8, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}
    f_cfg = {"log_modes": 7, "log_scale": 12.0, "jump_nodes": 12}
    e = Engine(p, 3, density_nodes=16)
    pr = PricingEngine(e, **cfg)
    print(
        "EXTENDED / RESTRICTED",
        len(Coordinates(p).names),
        len(Coordinates(p.restricted()).names),
        "premium",
        p.premium,
    )
    a = Arguments(z=6j, omega=0.5)
    z = e.evaluate(a, 0.04, v)
    dz = e.sensitivity(a, 0.04, v, argument="omega")
    print(
        "DENSITY TRANSFORM",
        z.value,
        "same value",
        abs(z.value - dz.value),
        "omega derivative",
        dz.derivative,
    )
    j = e.jet(Arguments(omega=1), 0.04, v, {"z": 2, "gamma_cross": 1})
    print("MIXED CUMULANTS", j.cumulants[(2, 0)], j.cumulants[(1, 1)])
    o = Option(100, 0.10)
    c = LinearPerpetual((0.002, 0.08, -0.04))
    inverse = AnchoredInversePerpetual(c.basis, 100.0)
    print(
        "PRICES",
        {
            "call": pr.price(o, S, v),
            "put": pr.price(replace(o, kind="put"), S, v),
            "continuous double KO": pr.price(
                ContinuousBarrier(o, 80, 115), S, v, barrier_modes=16, barrier_nodes=100
            ),
            "geometric Asian": pr.price(GeometricAsian(100, (0.03, 0.06, 0.10)), S, v),
            "forward start": pr.price(ForwardStart(0.04, 0.10), S, v),
            "compound": pr.price(Compound(o, 0.04, 2.0), S, v),
            "variance strike": pr.price(VarianceSwap(0.10), S, v, "variance"),
            "volatility strike": pr.price(
                VolatilitySwap(0.10), S, v, "volatility", nodes=16
            ),
        },
    )
    print(
        "FUNDING",
        {
            "linear continuous": c.funding_rate(p, v),
            "inverse continuous": inverse.funding_rate(p, v),
            "linear periodic": PeriodicFunding(c, 0.01).fair_rate(e, S, v),
            "inverse periodic": PeriodicFunding(inverse, 0.01).fair_rate(e, S, v),
        },
    )
    # Synthetic conditional Q quotes for two free parameters.
    quotes = (
        Quote(o, S, v, pr.price(o, S, v), 0.02),
        Quote(c, S, v, c.funding_rate(p, v), 0.002, "funding"),
    )
    start = replace(p, factor1=replace(p.factor1, kappa_q=3.4), lambda_q=0.7)
    cal = JointCalibration(start, MarketData(quotes=quotes), n=3, pricing_settings=cfg)
    fit = cal.fit(
        ["log_kappa_q1", "log_lambda_q"],
        bounds=[(np.log(2), np.log(6)), (np.log(0.3), np.log(1.5))],
        maxiter=18,
    )
    print(
        "CONDITIONAL FIT",
        fit.success,
        fit.parameters.factor1.kappa_q,
        fit.parameters.lambda_q,
        "objective",
        fit.objective,
        "rank",
        fit.information_rank,
    )
    # Concurrent quote likelihood at second observation. P return filter and
    # Q option/funding quote measurement maps share the same parameters.
    concurrent = {
        1: (
            Quote(c, S, v, c.funding_rate(p, v), 0.02, "funding"),
            Quote(o, S, v, pr.price(o, S, v), 0.8),
        )
    }
    data = MarketData((0.01, -0.01), (0.03, 0.03), v, quotes, concurrent)
    cal = JointCalibration(
        fit.parameters, data, n=3, pricing_settings=cfg, filter_settings=f_cfg
    )
    joint = cal.fit(["log_kappa_q1"], bounds=[(np.log(3.2), np.log(5.0))], maxiter=8)
    print(
        "JOINT FIT",
        joint.success,
        "kappa Q1",
        joint.parameters.factor1.kappa_q,
        "objective",
        joint.objective,
        "gradient",
        joint.gradient,
        "rank",
        joint.information_rank,
    )
    print(
        "FILTER",
        joint.diagnostics.get("filter_status"),
        "last filtered",
        joint.filtered_states[-1],
        "smoothed",
        joint.smoothed_states,
    )
    # Fit three contract basis coordinates on marked quotes and funding data.
    qs = []
    for vj in ((0.02, 0.01), (0.06, 0.015), (0.03, 0.045)):
        qs.extend(
            [
                Quote(c, S, vj, c.mark(S, vj), 0.01, "price", "venue"),
                Quote(c, S, vj, c.funding_rate(p, vj), 0.002, "funding", "venue"),
            ]
        )
    bf = fit_model_and_basis(
        JointCalibration(p, MarketData(quotes=tuple(qs)), n=3, pricing_settings=cfg),
        {"venue": LinearPerpetual()},
        maxiter=20,
    )
    print("BASIS FIT", bf.success, bf.contracts["venue"].basis, "rank", bf.rank)
    # All instruments share the same scenario state paths; explicit costs/margin.
    pr2 = PricingEngine(Engine(joint.parameters, 3), **cfg)
    portfolio = Portfolio(
        [
            Holding(Stock(), 0.1, "stock", 0.01, 1),
            Holding(o, 0.0, "call", 0.01, 2),
            Holding(c, 0.0, "linear", 0.01, 10),
            Holding(inverse, 0.0, "inverse", 0.001, 1),
        ]
    )
    # Do not use a signed/invalid smoothed covariance as a positive probability law.
    # Use a known conditional state for this separate scenario demonstration.
    sc = portfolio.scenarios(pr2, S, v, 0.01, paths=256, steps=24, seed=7)
    opt = portfolio.optimize(
        sc, risk_aversion=0.2, bounds=[(-1, 1)] * 4, gross_limit=1.5, margin_budget=8.0
    )
    print(
        "PORTFOLIO",
        opt.success,
        opt.positions,
        "mean gain after turnover",
        opt.expected_gain,
        "variance",
        opt.variance,
        "margin",
        opt.margin_used,
    )
    cv = portfolio.optimize_cvar(
        sc,
        confidence=0.95,
        risk_aversion=0.5,
        bounds=[(-1, 1)] * 4,
        gross_limit=1.5,
        margin_budget=8.0,
    )
    print("CVAR", cv)
    # Empirical cutoff/scale check does not pretend to certify continuum accuracy.
    ad = AdaptiveEngine(
        p,
        atol=1e-5,
        rtol=1e-5,
        cutoffs=(3, 4, 5),
        log_modes=(6, 8, 10),
        density_nodes=16,
        jump_nodes=16,
        quad_nodes=48,
    )
    rr = ad.transform(Arguments(z=6j, omega=1), 0.04, v)
    print("REFINEMENT", rr.status, rr.estimated_change)


if __name__ == "__main__":
    main()
