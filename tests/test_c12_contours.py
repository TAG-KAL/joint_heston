"""Fixed-node research diagnostics against dense exponentiation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.spectral.contour_rules import (
    MeasuredShifts,
    fixed_contour_experiment,
    make_generator,
)
from joint_heston import JointCalibration, MarketData, Option, Quote, benchmark
from joint_heston.numerics.structured_exponential import contour_action


def kernel(n=2, m=5):
    g = make_generator(n, m)
    B = np.kron(g.log.values(0.0)[:, None], np.eye(n * n))
    reference = expm(0.025 * g.G.dense()) @ B
    return MeasuredShifts(g.canonical), B, reference


def test_fixed_nodes_need_an_independent_reference():
    G, B, reference = kernel()
    controls = {"alpha": 5.0, "extent": 3.45, "rtol": 1e-10, "atol": 1e-13}
    for nodes, passes in [(12, False), (20, True)]:
        G.reset_counts()
        result = fixed_contour_experiment(
            G, 0.025, B, reference, nodes=nodes, **controls
        )
        assert G.nodes == result["node_evaluations"] == nodes
        assert result["passes_reference_and_bounds"] is passes
        assert (result["maximum_column_error_over_budget"] <= 1) == passes
        G.reset_counts()
        fixed_contour_experiment(G, 0.025, B, reference, nodes=nodes, **controls)
        assert G.factorizations == 0 and G.nodes == nodes
    with pytest.raises(ValueError):
        contour_action(G, 0.025, B[None], rule="fixed")
    with pytest.raises(ValueError):
        fixed_contour_experiment(G, 0.025, B, None, nodes=20, **controls)


@pytest.mark.parametrize("rule", ["adaptive", "nested"])
def test_accepted_contour_counts_shift_requests(rule):
    G, B, reference = kernel()
    actual, report = contour_action(G, 0.025, B[None], extent=3.45, rule=rule)
    np.testing.assert_allclose(actual[0], reference, rtol=3e-11, atol=4e-12)
    assert report.node_evaluations == G.nodes
    if rule == "nested":
        assert G.nodes == report.half_intervals + 1
    else:
        assert G.nodes > report.half_intervals
    G.reset_counts()
    with pytest.raises(ArithmeticError, match="tail"):
        contour_action(G, 0.025, B[None], extent=1.0, rule=rule)
    assert G.nodes == 0


def test_enclosure_bounds_dense_support_and_shifted_resolvent():
    g = make_generator(3, 6)
    time, alpha = 0.025, 5.0
    A = time * g.G.dense()
    H = (A + A.T) / 2
    K = (A - A.T) / (2j)
    beta = g.canonical.enclosure(time, alpha)
    for t in np.linspace(-2.0, 2.0, 51):
        support = np.linalg.eigvalsh(H + t * K)[-1] - alpha * t * t
        assert support <= beta + 2e-13
    for u in [0.0, 0.7, 2.3, 3.45]:
        z = alpha * (1 + 1j * u) ** 2
        minimum = np.linalg.svd(z * np.eye(len(A)) - A, compute_uv=False)[-1]
        assert minimum >= (alpha - beta) / np.hypot(1.0, u) - 2e-13


def test_contour_resolves_small_kappa_derivative_in_synthetic_fit():
    model = benchmark()
    model = replace(model, factor1=replace(model.factor1, kappa_q=3.3), lambda_q=0.65)
    quote = Quote(Option(90, 0.25, "put"), 100, (0.028, 0.018), 1.0, 0.1)
    settings = {"log_modes": 8, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}

    def jacobian(method):
        cal = JointCalibration(
            model,
            MarketData(quotes=(quote,)),
            n=3,
            pricing_settings=dict(settings, propagation=method),
        )
        return cal.analytic_jacobian(free=("log_kappa_q1",))[0]

    np.testing.assert_allclose(jacobian("contour"), jacobian("taylor"), rtol=2e-11)


def test_restarted_krylov_preserves_mixed_affine_columns_and_global_tolerance():
    from joint_heston.numerics.structured_exponential import krylov_action

    g = make_generator(2, 5)
    t = 0.25
    rng = np.random.default_rng(125)
    B = rng.normal(size=(g.size, 2)) * (1 + 1j) * [1.0, 1e-5]
    source = 1j * rng.normal(size=B.shape) * [1.0, 1e-5]
    A = np.zeros((g.size + 2, g.size + 2), complex)
    A[: g.size, : g.size] = g.G.dense().T
    A[: g.size, g.size :] = source
    expected = (expm(t * A) @ np.vstack([B, np.eye(2)]))[: g.size]
    settings = {"adjoint": True, "max_dimension": 12, "rtol": 1e-8, "atol": 1e-15}
    with pytest.raises(ArithmeticError, match="Krylov residual"):
        krylov_action(g.canonical, t, B, source, max_substeps=1, **settings)
    value = krylov_action(g.canonical, t, B, source, max_substeps=16, **settings)
    assert np.all(
        np.linalg.norm(value - expected, axis=0)
        <= settings["atol"] + settings["rtol"] * np.linalg.norm(expected, axis=0)
    )


def test_woodbury_gmres_fallback_solves_the_full_shifted_operator(monkeypatch):
    from functools import wraps

    from joint_heston import Engine, LogLaguerre
    from joint_heston.numerics import canonical
    from joint_heston.pricing.realspace import RealGenerator

    g = RealGenerator(
        Engine(replace(benchmark(), lambda_p=5.0), 2), LogLaguerre(5), "P"
    )
    A = g.G.dense()
    rng = np.random.default_rng(303)
    B = rng.normal(size=(g.size, 2)) + 1j * rng.normal(size=(g.size, 2))
    B[:, 1] = 0.0
    original = canonical.gmres
    calls = []

    @wraps(original)
    def record(*args, **kwargs):
        calls.append(kwargs["M"])
        return original(*args, **kwargs)

    monkeypatch.setattr(canonical, "gmres", record)
    shift = 0.05 + 0.1j
    for adjoint, matrix in [(False, A), (True, A.T)]:
        calls.clear()
        solution = g.canonical.shifted(shift, adjoint=adjoint).solve(B)
        assert len(calls) == 1 and calls[0] is not None
        residual = shift * solution - matrix @ solution - B
        assert np.linalg.norm(residual[:, 0]) <= 1e-13 * np.linalg.norm(B[:, 0])
        np.testing.assert_array_equal(solution[:, 1], 0)


def test_shifted_acceptance_is_independent_of_rhs_scale():
    g = make_generator(2, 5)
    shift = 2 + 1j
    factors = np.array([1e-180, 1.0, 1e175])
    b = np.random.default_rng(441).normal(size=g.size)
    rhs = b[:, None] * factors
    solver = g.canonical.shifted(shift)
    x = solver.solve(rhs) / factors
    residual = shift * x - g.G.dense() @ x - b[:, None]
    assert np.all(np.linalg.norm(residual, axis=0) < 1e-13 * np.linalg.norm(b))
    with pytest.raises(ValueError, match="native state"):
        solver.solve(rhs.T)


@pytest.mark.parametrize("scale", [1e-180, 1e175])
def test_krylov_preserves_scale_of_affine_rhs(scale):
    from joint_heston.numerics.structured_exponential import krylov_action

    g = make_generator(2, 5)
    rng = np.random.default_rng(55)
    initial = rng.normal(size=g.size)
    source = 1j * rng.normal(size=g.size)
    t = 0.2
    augmented = np.zeros((g.size + 1, g.size + 1), complex)
    augmented[:-1, :-1] = g.G.dense()
    augmented[:-1, -1] = source
    expected = (expm(t * augmented) @ np.r_[initial, 1.0])[:-1]
    value = krylov_action(
        g.canonical, t, scale * initial, scale * source, atol=scale * 1e-13
    )
    np.testing.assert_allclose(value / scale, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("rule", ["nested", "adaptive"])
@pytest.mark.parametrize("scale", [1e-180, 1e175])
def test_contour_acceptance_preserves_physical_column_scale(rule, scale):
    g = make_generator(2, 5)
    b = np.random.default_rng(122).normal(size=(g.size, 1))
    ref = expm(0.025 * g.G.dense()) @ b
    actual, _ = contour_action(
        g.canonical, 0.025, (b * scale)[None], atol=1e-13 * scale, rule=rule
    )
    assert np.linalg.norm(actual[0] / scale - ref) <= 1e-13 + 1e-10 * np.linalg.norm(
        ref
    )
