"""Small runnable example. Illustrative, not market data or certified prices."""

from dataclasses import replace

import numpy as np

from joint_heston import *
from joint_heston.constraints import diagnostics
from joint_heston.numerics import call_surface_diagnostics, option_refinement
from joint_heston.observations import gaussian_quote_likelihood


def main():
    P = benchmark()
    V = (0.028, 0.018)
    S = 100
    T = 0.15
    E = Engine(P, 4)
    pr = OptionPricer(E, log_modes=18, quad_nodes=100, jump_nodes=48)
    print("Constraints:", diagnostics(P))
    strikes = [90, 95, 100, 105, 110]
    calls = pr.surface([Option(K, T) for K in strikes], S, V)
    print("Calls:", dict(zip(strikes, calls.round(6))))
    print("Surface diagnostics:", call_surface_diagnostics(P, S, T, strikes, calls))
    print("Unique propagated payoff states:", len(pr._cache))
    o = Option(100, T, "put")
    print("European put:", pr.price(o, S, V))
    print("Bermudan put:", pr.price(Option.american_grid(100, T, "put", 4), S, V))
    b = Barrier(Option(100, T), (0.05, 0.1, T), upper=110)
    print(
        "Up-and-out / up-and-in:",
        pr.price(b, S, V),
        pr.price(replace(b, knock="in"), S, V),
    )
    print("Cash digital:", pr.price(Option(100, T, "call", "cash_digital"), S, V))
    print("Asset digital:", pr.price(Option(100, T, "call", "asset_digital"), S, V))
    print("Asian:", price_path(P, Asian(100, T), S, V, paths=2048, steps=64, seed=7))
    c = LinearPerpetual((0.001, 0.08, -0.04))
    print(
        "Perpetual mark/funding rate/expected Q cash:",
        c.mark(S, V),
        c.funding_rate(P, V),
        expected_funding(E, c, S, V, T, "Q"),
    )
    print("Forward mark:", Futures(T).mark(P, S))
    print("Variance strike:", VarianceSwap(T).fair_strike(E, V))
    q = Quote(c, S, V, c.funding_rate(P, V), 0.001, "funding")
    print(
        "Quote likelihood + particle filter:",
        ParticleFilter(P, 256, 8, seed=7)
        .run([0.01, -0.02], 0.04, V, {1: gaussian_quote_likelihood(pr, [q])})
        .log_likelihood,
    )
    f = DirectReturnFilter(Engine(P, 2), log_modes=24)
    print(
        "Direct Laguerre return likelihood:",
        f.run([0.01, -0.02], 0.04, [1, 0, 0, 0])[1],
    )
    obj = JointObjective([q], n=3)
    start = replace(P, factor1=replace(P.factor1, kappa_q=3.3))
    fit, sol = fit_joint(
        start, obj, ["log_kappa_q1"], [(np.log(2), np.log(6))], maxiter=12
    )
    print(
        "Synthetic funding fit:",
        fit.factor1.kappa_q,
        "objective",
        sol.fun,
        "success",
        sol.success,
    )
    rr = option_refinement(
        P,
        Option(100, T),
        S,
        V,
        [
            (4, {"log_modes": 12, "quad_nodes": 80}),
            (4, {"log_modes": 18, "quad_nodes": 100}),
            (4, {"log_modes": 24, "quad_nodes": 120}),
        ],
    )
    print("Refinement:", rr)


if __name__ == "__main__":
    main()
