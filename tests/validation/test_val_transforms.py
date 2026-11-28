"""Conditional transforms against the independent affine reference and each other."""

import numpy as np
import pytest
from budget import check

from joint_heston import Arguments, Engine
from joint_heston.engine import TRANSFORM_BACKENDS
from validation import measure
from validation.reference import closed_form_transform
from validation.scenarios import get

CASES = list(measure.transform_cases())


@pytest.mark.parametrize("case", CASES, ids=lambda c: measure.transform_key(*c)[10:])
def test_transform_error_within_budget(case):
    check(measure.transform_key(*case), measure.transform_error(*case))


@pytest.mark.parametrize("name", measure.TRANSFORM_GRID["scenarios"])
def test_transform_error_falls_with_cutoff(name):
    """Refining 6 -> 10 must not make anything worse, and must help where it can."""
    for tau in measure.TRANSFORM_GRID["maturities"]:
        for u in measure.TRANSFORM_GRID["frequencies"]:
            lo = measure.transform_error(name, 6, "full", "Q", tau, u)
            hi = measure.transform_error(name, 10, "full", "Q", tau, u)
            assert hi <= max(lo, measure.FLOOR), (tau, u, lo, hi)
            if lo > 1e-9:
                assert hi < lo / 5, f"tau={tau} u={u}: {lo:.2e} -> {hi:.2e}"


@pytest.mark.parametrize("name", ["benchmark", "strong_cross"])
def test_backends_agree_on_correlated_model(name):
    s = get(name)
    engine = Engine(s.params, (5, 6))
    args = Arguments(z=8j, omega=1, p=(-0.4, -0.1))
    ref = engine.evaluate(args, 0.15, s.variance, "full", backend="action").value
    for backend in TRANSFORM_BACKENDS:
        value = engine.evaluate(args, 0.15, s.variance, "full", backend=backend).value
        assert abs(value - ref) <= 1e-9, backend


@pytest.mark.slow
@pytest.mark.parametrize(
    "name", ["benchmark_decoupled", "low_feller", "high_vol_of_vol"]
)
def test_transform_convergence_rate(name):
    """Error must decay geometrically in the cutoff until it reaches roundoff."""
    s = get(name)
    cutoffs = (4, 6, 8, 10, 12, 16, 20)
    for tau, u in ((0.04, 20.0), (0.5, 8.0), (0.5, 20.0)):
        ref = closed_form_transform(s.decoupled, 1j * u, tau, s.variance)
        errs = np.array(
            [
                abs(
                    Engine(s.decoupled, n)
                    .evaluate(Arguments(z=1j * u, omega=1), tau, s.variance, "full")
                    .value
                    - ref
                )
                for n in cutoffs
            ]
        )
        live = errs > 1e-12
        assert np.all(errs[1:] <= 2 * errs[:-1] + 1e-13), errs  # no blow-up
        if live.sum() >= 3:
            slope = np.polyfit(np.array(cutoffs)[live], np.log(errs[live]), 1)[0]
            assert slope < -0.2, f"tau={tau} u={u}: slow decay {errs}"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["benchmark", "strong_cross", "high_vol_of_vol_corr"])
def test_correlated_methods_self_converge(name):
    """No exact reference: methods must converge to a common limit as n grows.

    Measured 2026-11-27: with the non-affine correlations on, convergence in
    the variance cutoff is *algebraic* (log-log slope -1.4 to -2.9, not
    monotone). The decoupled twins converge exponentially to 1e-15 by n=24.
    The sqrt(v1 v2) cross terms are the likely cause. This test pins the
    algebraic rate. A basis change that restores spectral convergence should
    tighten the slope bound.
    """
    s = get(name)
    args = Arguments(z=8j, omega=1)
    tau = 0.15
    cutoffs = np.array([6, 8, 12, 16, 20])
    fine = Engine(s.params, 32).evaluate(args, tau, s.variance, "full").value
    for method in ("full", "triangular"):
        errs = np.array(
            [
                abs(
                    Engine(s.params, n).evaluate(args, tau, s.variance, method).value
                    - fine
                )
                for n in cutoffs
            ]
        )
        slope = np.polyfit(np.log(cutoffs), np.log(errs), 1)[0]
        assert slope < -1.0, (method, slope, errs)
        assert errs[-1] < 2e-4, (method, errs)
