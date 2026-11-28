"""Conditional log-return transforms, their structural gradient and the
variance resolvent solves underneath them.

Decoupled regimes use the exact affine closed form; correlated regimes use a
high-cutoff self-reference (``self_converged_error``).
"""

from functools import cache

import numpy as np
import pytest

from joint_heston import Arguments, Engine
from validation.scenarios import get

from .references import transform

FREQUENCIES = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 30.0)
BACKENDS = ("action", "dense", "contour", "schur", "tridiagonal")


def _sweep(engine, s, tau, measure, method, backend):
    omega = int(measure == "Q")
    return np.array(
        [
            engine.evaluate(
                Arguments(z=1j * u, omega=omega),
                tau,
                s.variance,
                method,
                backend=backend,
            ).value
            for u in FREQUENCIES
        ]
    )


@cache
def _self_reference(name, tau, measure):
    s = get(name)
    return _sweep(Engine(s.params, 24), s, tau, measure, "full", "action")


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("tau", (0.02, 0.25, 2.0), ids=lambda t: f"T{t:.3g}")
@pytest.mark.parametrize(
    "name", ["benchmark_decoupled", "high_vol_of_vol", "benchmark"]
)
def test_transform_sweep(run, name, tau, backend, n):
    """Eight frequencies on a fresh engine: setup plus per-query cost (Q measure)."""
    s = get(name)
    if s.is_decoupled:
        ref, label = transform(name, tau, FREQUENCIES), "error"
    else:
        ref, label = _self_reference(name, tau, "Q"), "self_converged_error"
    run(
        lambda eng: _sweep(eng, s, tau, "Q", "triangular", backend),
        setup=lambda: Engine(s.params, n),
        accuracy=lambda v: {label: np.abs(v - ref).max()},
        rounds=2,
        scenario=name,
        maturity=tau,
        backend=backend,
        n=n,
        queries=len(FREQUENCIES),
    )


@pytest.mark.parametrize("method", ["triangular", "full", "continuum"])
@pytest.mark.parametrize("measure", ["P", "Q"])
def test_transform_methods(run, method, measure):
    """Solution methods on the default backend, both measures, exact reference."""
    name, tau = "benchmark_decoupled", 0.25
    s = get(name)
    ref = transform(name, tau, FREQUENCIES, measure)
    run(
        lambda eng: _sweep(eng, s, tau, measure, method, None),
        setup=lambda: Engine(s.params, 8),
        accuracy=lambda v: {"error": np.abs(v - ref).max()},
        rounds=3,
        method=method,
        measure=measure,
    )


@pytest.mark.parametrize("method", ["full", "triangular"])
def test_structural_gradient(run, method):
    """All 19 natural-coordinate directional derivatives of one transform."""
    s = get("benchmark")
    args = Arguments(z=5j, omega=1)
    tau = 0.15

    def gradient(engine):
        return np.array(
            [
                engine.sensitivity(
                    args, tau, s.variance, direction=np.eye(19)[i], method=method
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
    plan = engine.variance_resolvent(args, method=method)
    run(
        lambda solver: solver.solve(rhs),
        setup=lambda: plan.shifted(shift),
        accuracy=lambda x: {
            "relative_residual": np.linalg.norm(shift * x - plan.action(x) - rhs)
            / np.linalg.norm(rhs)
        },
        rounds=5,
        method=method,
        n=n,
    )
