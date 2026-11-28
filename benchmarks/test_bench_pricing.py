"""Work-precision benchmarks: every timing carries its error against a reference.

Decoupled regimes use the exact Fourier reference. Correlated regimes use a
high-cutoff self-reference, labelled ``self_converged_error``.
"""

from functools import cache

import numpy as np
import pytest

from joint_heston import Arguments, DirectEuropean, Engine
from joint_heston.contracts.options import Option
from joint_heston.pricing.options import OptionPricer
from validation.reference import closed_form_transform, european
from validation.scenarios import get

FREQUENCIES = tuple(float(u) for u in (1, 2, 4, 8, 12, 16, 20, 30))
TAU = 0.15


@cache
def _reference_sweep(name, decoupled):
    s = get(name)
    if decoupled:
        return np.array(
            [
                closed_form_transform(s.decoupled, 1j * u, TAU, s.variance)
                for u in FREQUENCIES
            ]
        )
    engine = Engine(s.params, 24)
    return np.array(
        [
            engine.evaluate(Arguments(z=1j * u, omega=1), TAU, s.variance, "full").value
            for u in FREQUENCIES
        ]
    )


def _sweep(engine, s, method, backend):
    return np.array(
        [
            engine.evaluate(
                Arguments(z=1j * u, omega=1), TAU, s.variance, method, backend=backend
            ).value
            for u in FREQUENCIES
        ]
    )


@pytest.mark.parametrize("n", [8, 12, 16])
@pytest.mark.parametrize(
    "backend", ["action", "dense", "contour", "schur", "tridiagonal"]
)
@pytest.mark.parametrize("name", ["benchmark", "benchmark_decoupled"])
def test_transform_sweep(run, name, backend, n):
    """Eight frequencies on a fresh engine: engine setup plus per-query cost."""
    s = get(name)
    decoupled = s.is_decoupled
    ref = _reference_sweep(name, decoupled)
    params = s.params
    label = "error" if decoupled else "self_converged_error"
    run(
        lambda eng: _sweep(eng, s, "full", backend),
        setup=lambda: Engine(params, n),
        accuracy=lambda v: {label: np.abs(v - ref).max()},
        rounds=3,
        scenario=name,
        backend=backend,
        n=n,
        queries=len(FREQUENCIES),
    )


SURFACE = (85.0, 95.0, 100.0, 105.0, 115.0)


@pytest.mark.parametrize("setting", [(6, 24), (8, 40)], ids=lambda x: f"n{x[0]}M{x[1]}")
@pytest.mark.parametrize("propagation", ["taylor", "contour", "auto"])
def test_direct_european_surface(run, propagation, setting):
    """Five puts at one maturity (one propagation), exact error vs Fourier."""
    n, modes = setting
    s = get("benchmark_decoupled")
    exact = np.array(
        [european(s.params, s.spot, K, TAU, s.variance, "put") for K in SURFACE]
    )

    def build():
        return DirectEuropean(
            Engine(s.params, n),
            log_modes=modes,
            log_scale=6,
            jump_nodes=64,
            source_nodes=128,
            propagation=propagation,
        )

    def price(pricer):
        return np.array(
            [pricer.price(s.spot, K, TAU, s.variance, "put").value for K in SURFACE]
        )

    run(
        price,
        setup=build,
        accuracy=lambda p: {"error": np.abs(p - exact).max()},
        rounds=3,
        n=n,
        log_modes=modes,
        propagation=propagation,
        strikes=len(SURFACE),
    )


@pytest.mark.parametrize("modes", [24, 40])
def test_option_pricer_surface(run, modes):
    """Calls and puts through the real-space pricer; records parity residual too."""
    s = get("benchmark_decoupled")
    P = s.params
    exact_put = np.array(
        [european(P, s.spot, K, TAU, s.variance, "put") for K in SURFACE]
    )
    exact_call = np.array(
        [european(P, s.spot, K, TAU, s.variance, "call") for K in SURFACE]
    )

    def price(pricer):
        c = np.array(
            [
                float(pricer.price(Option(K, TAU, "call"), s.spot, s.variance))
                for K in SURFACE
            ]
        )
        p = np.array(
            [
                float(pricer.price(Option(K, TAU, "put"), s.spot, s.variance))
                for K in SURFACE
            ]
        )
        return c, p

    def accuracy(cp):
        c, p = cp
        K = np.array(SURFACE)
        parity = c - p - s.spot * np.exp(-P.q * TAU) + K * np.exp(-P.r * TAU)
        return {
            "call_error": np.abs(c - exact_call).max(),
            "put_error": np.abs(p - exact_put).max(),
            "parity_residual": np.abs(parity).max(),
        }

    run(
        price,
        setup=lambda: OptionPricer(Engine(P, 6), log_modes=modes, jump_nodes=64),
        accuracy=accuracy,
        rounds=3,
        log_modes=modes,
    )


@pytest.mark.parametrize("method", ["full", "triangular"])
def test_structural_gradient(run, method):
    """All 19 natural-coordinate directional derivatives of one transform."""
    s = get("benchmark")
    args = Arguments(z=5j, omega=1)

    def gradient(engine):
        return np.array(
            [
                engine.sensitivity(
                    args, TAU, s.variance, direction=np.eye(19)[i], method=method
                ).derivative
                for i in range(19)
            ]
        )

    run(
        gradient,
        setup=lambda: Engine(s.params, 6),
        rounds=3,
        method=method,
        directions=19,
    )


@pytest.mark.parametrize("n", [16, 32])
@pytest.mark.parametrize("method", ["schur", "tridiagonal"])
def test_variance_resolvent_solve(run, method, n):
    s = get("benchmark")
    engine = Engine(s.params, n)
    args = Arguments(z=20j, omega=1)
    rng = np.random.default_rng(1311)
    rhs = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    shift = 150 + 200j

    def solve(solver):
        return solver.solve(rhs)

    plan = engine.variance_resolvent(args, method=method)
    run(
        solve,
        setup=lambda: plan.shifted(shift),
        accuracy=lambda x: {
            "relative_residual": np.linalg.norm(shift * x - plan.action(x) - rhs)
            / np.linalg.norm(rhs)
        },
        rounds=5,
        method=method,
        n=n,
    )
