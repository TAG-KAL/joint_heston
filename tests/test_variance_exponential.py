import numpy as np
import pytest
from scipy.linalg import expm

from joint_heston import Arguments, Engine, benchmark
from joint_heston.numerics.variance_exponential import (
    _log_norm_bound,
    variance_contour,
    variance_exponential,
)


@pytest.mark.parametrize("method", ["schur", "tridiagonal"])
@pytest.mark.parametrize("independent", [True, False])
def test_shifted_exponential_matches_complex_tensor(method, independent):
    engine = Engine(benchmark(), (4, 3), density_nodes=8)
    args = Arguments(z=13j, omega=0.4)
    plan = engine.variance_resolvent(args, method)
    rng = np.random.default_rng(10)
    terminal = rng.normal(size=(*plan.shape, 2, 2))
    matrix = engine.operators(args)[1][int(independent)].dense()
    growth = np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)[-1]
    assert growth < _log_norm_bound(plan, independent) + 1e-12
    value = variance_exponential(plan, 0.035, terminal, independent=independent)
    exact = expm(0.035 * matrix) @ terminal.reshape(plan.size, -1, order="F")
    np.testing.assert_allclose(
        value, exact.reshape(terminal.shape, order="F"), rtol=3e-10, atol=1e-12
    )


def test_tiny_time_and_insufficient_dimension():
    plan = Engine(benchmark(), 3).variance_resolvent(Arguments(z=8j))
    terminal = np.arange(9).reshape(plan.shape) + 1j
    np.testing.assert_array_equal(variance_exponential(plan, 0, terminal), terminal)
    with np.errstate(over="raise"):
        np.testing.assert_allclose(
            variance_exponential(plan, 1e-310, terminal), terminal, atol=2e-14
        )
    with pytest.raises(ArithmeticError):
        variance_exponential(plan, 0.04, terminal, max_dimension=1, max_substeps=1)


@pytest.mark.parametrize("independent,rule", [(False, "nested"), (True, "adaptive")])
def test_variance_contour_complex_batched_rhs(independent, rule):
    engine = Engine(benchmark(), (2, 3), density_nodes=8)
    args = Arguments(z=13j, omega=0.4)
    plan = engine.variance_resolvent(args)
    rng = np.random.default_rng(73)
    shape = (*plan.shape, 2)
    terminal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    time = 0.025
    value, report = variance_contour(
        plan, time, terminal, independent=independent, rule=rule
    )
    assert report.rule == rule
    assert report.beta < report.alpha
    assert report.node_evaluations > 2 * report.half_intervals
    generator = engine.operators(args)[1][int(independent)].dense()
    exact = expm(time * generator) @ terminal.reshape(plan.size, -1, order="F")
    np.testing.assert_allclose(
        value, exact.reshape(shape, order="F"), rtol=1e-9, atol=1e-11
    )


def test_variance_contour_rejects_insufficient_extent():
    engine = Engine(benchmark(), (2, 3))
    plan = engine.variance_resolvent(Arguments(z=13j, omega=1))
    with pytest.raises(ArithmeticError, match="(?i)tail|extent"):
        variance_contour(plan, 0.025, np.ones(plan.shape), extent=1.0)


def test_small_contour_reuses_one_factor_across_shifts_and_maturities(monkeypatch):
    from joint_heston.numerics import variance_exponential as implementation

    engine = Engine(benchmark(), (3, 4))
    args = Arguments(z=20j, omega=1)
    plan = engine.variance_resolvent(args)
    terminal = engine.initial(args.p)
    dense = engine.operators(args)[1][0].dense()
    factor = implementation.schur
    calls = []

    def count_factor(matrix, **kwargs):
        calls.append(matrix.shape)
        return factor(matrix, **kwargs)

    monkeypatch.setattr(implementation, "schur", count_factor)
    for tau in (0.02, 0.04):
        value, info = variance_contour(plan, tau, terminal)
        assert info.node_evaluations > 1
        np.testing.assert_allclose(
            value.ravel(order="F"),
            expm(tau * dense) @ terminal.ravel(order="F"),
            rtol=1e-10,
            atol=1e-12,
        )
    assert calls == [(plan.size, plan.size)]
