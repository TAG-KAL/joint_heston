"""Run from repository root: python -m examples.run_model"""

from dataclasses import replace
from time import perf_counter

import numpy as np

from joint_heston import (
    Arguments,
    Engine,
    benchmark,
    european,
    implied_funding,
    perp_price,
    stationary,
    variance_swap,
)
from joint_heston.calibration import Observation, fit_transform_features
from joint_heston.differentiation import log_cumulants, return_jet


def main():
    p = benchmark()
    v = (0.028, 0.018)
    t = 0.04
    print("C.6 benchmark: minimum correlation eigenvalue =", np.linalg.eigvalsh(p.C)[0])
    print("Constant premium:", p.premium)
    print("\nConditional transforms at z=8i, tau=.04:")
    print(" N       omega=0                    omega=.5                   omega=1")
    for n in (8, 16, 24):
        e = Engine(p, n, density_nodes=48)
        vals = [e.evaluate(Arguments(z=8j, omega=w), t, v).value for w in (0, 0.5, 1)]
        print(f"{n:2d}  " + "  ".join(f"{x.real:.10f}{x.imag:+.10f}j" for x in vals))
    e = Engine(p, 16)
    queries = [
        (Arguments(z=z * 1j, omega=w), d)
        for z in (4, 12)
        for w in (0, 1)
        for d in (0.03, 0.08)
    ]
    start = perf_counter()
    e.train(queries, 8)
    print("\nReduced-basis training seconds:", round(perf_counter() - start, 4))
    a = Arguments(z=8j, omega=1)
    y = e.evaluate(a, t, v)
    r = e.evaluate(a, t, v, "reduced")
    print("Reduced conditional discrepancy:", abs(y.value - r.value))
    mom, _, res = stationary(p, 24)
    print("Stationary mixed moment:", mom[1, 1], "linear residual:", res)
    jet = return_jet(e, Arguments(), t, v, 4)
    mean, var = log_cumulants(*jet[:3])
    print("Physical log-return mean / variance:", mean.real, var.real)
    print("Q continuous realized variance swap:", variance_swap(e, 0.15, v))
    basis = (0.001, 0.08, -0.04)
    print("Illustrative compatible perpetual mark:", perp_price(100, v, basis))
    print("Implied local funding coefficients:", implied_funding(p, basis))
    # Moderate Fourier cutoff and small spectral cutoff; demonstration only.
    eopt = Engine(p, 10)
    call = european(eopt, 100, 100, 0.15, v, cutoff=90, nodes=48)
    put = european(eopt, 100, 100, 0.15, v, kind="put", cutoff=90, nodes=48)
    print("Illustrative European call / put:", call, put)
    # Same finite Galerkin model for generation and fitting, hence not market evidence.
    ecal = Engine(p, 6)
    obs = []
    for z in (4j, 10j, 18j):
        for tau in (0.12, 0.5):
            a = Arguments(z=z, omega=1)
            obs.append(Observation(a, tau, v, ecal.evaluate(a, tau, v, "full").value))
    start = replace(p, lambda_q=0.65, factor1=replace(p.factor1, kappa_q=3.3))
    fit, sol = fit_transform_features(
        start, obs, ["kappa_q1", "lambda_q"], ([2, 0.1], [8, 2]), n=6
    )
    print(
        "Synthetic calibration: kappa_q1, lambda_q =",
        fit.factor1.kappa_q,
        fit.lambda_q,
        "cost =",
        sol.cost,
        "success =",
        sol.success,
    )


if __name__ == "__main__":
    main()
