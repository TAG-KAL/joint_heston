"""Regression checks for variance Krylov bounds, density projection and contours."""

import time

import numpy as np
import pytest
from scipy.linalg import eigvalsh, expm

from joint_heston import Arguments, Engine, LogLaguerre, benchmark
from joint_heston.direct import DirectEuropean, Tensor3
from joint_heston.model import coefficients
from joint_heston.numerics.structured_exponential import contour_action, krylov_action
from joint_heston.numerics.variance_exponential import (
    _finite_matrix,
    _VarianceAction,
    variance_exponential,
)
from joint_heston.pricing.realspace import RealGenerator
from joint_heston.spectral.tensor import generators

ARGS = Arguments(z=5j, omega=0.4, p=(0.3, -0.2))


@pytest.mark.parametrize("n", [8, 16])
def test_variance_log_norm_is_exact_upper_bound(n):
    plan = Engine(benchmark(), n).variance_resolvent(ARGS)
    bound = _VarianceAction(plan, False, 1e-10).log_bound
    M = _finite_matrix(plan, False)
    exact = eigvalsh((M + M.conj().T) / 2)[-1]
    # Termwise bounds were 13.5 and 34 here, with an exact value near -0.57.
    assert exact <= bound <= exact + 1e-8


@pytest.mark.parametrize("backend", ["schur", "tridiagonal"])
def test_variance_krylov_matches_dense_exponential_quickly(backend):
    engine = Engine(benchmark(), 12)
    plan = engine.variance_resolvent(ARGS, backend)
    X = engine.initial(ARGS.p)
    start = time.perf_counter()
    value = variance_exponential(plan, 0.5, X)
    elapsed = time.perf_counter() - start
    ref = expm(0.5 * _finite_matrix(plan, False)) @ X.ravel(order="F")
    np.testing.assert_allclose(value.ravel(order="F"), ref, rtol=1e-9, atol=1e-12)
    assert elapsed < 5


def test_resolvent_uses_assembled_density_without_engine_cache():
    engine = Engine(benchmark(), 10, density_nodes=10)
    plan = engine.variance_resolvent(ARGS)
    assert plan.correction._density_matrix is not None
    assert engine._density_matrix is None
    c = coefficients(engine.params, ARGS)
    ref = generators(engine.params, c, engine.bases, engine.density)[0]
    rng = np.random.default_rng(5)
    X = rng.normal(size=plan.shape) + 1j * rng.normal(size=plan.shape)
    scale = np.abs(ref.action(X)).max()
    assert np.abs(plan.action(X) - ref.action(X)).max() <= 1e-14 * scale
    assert np.abs(plan.action(X, adjoint=True) - ref.adjoint(X)).max() <= 1e-14 * scale
    # Once the engine has a projection, the resolvent shares it.
    engine.operators(ARGS)
    other = engine.variance_resolvent(ARGS, "tridiagonal")
    assert other.correction._density_matrix is engine._density_matrix


def test_krylov_keeps_complex_basis_for_real_terminal_data():
    # Discarding the imaginary part of each shift-invert vector exhausted
    # the Krylov budget here (448 actions) instead of converging (48).
    plan = Engine(benchmark(), 12).variance_resolvent(ARGS)
    action = _VarianceAction(plan, False, 1e-10)
    real = np.random.default_rng(3).normal(size=plan.size)
    value = krylov_action(action, 0.5, real)
    ref = expm(0.5 * _finite_matrix(plan, False)) @ real
    np.testing.assert_allclose(value, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("rule", ["nested", "adaptive"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_contour_substeps_with_source_and_taylor_coupling(rule, adjoint):
    rng = np.random.default_rng(17)
    g = RealGenerator(Engine(benchmark(), (2, 2)), LogLaguerre(6), "P")
    G, n = g.canonical, g.size
    t = 8.0
    assert G.enclosure(t, 5.0) >= 5.0
    op = Tensor3(g.shape, [(0.2, tuple(rng.normal(size=(k, k)) for k in g.shape))])
    initial = rng.normal(size=(2, n, 2))
    sources = rng.normal(size=(2, n, 2))
    value, report = contour_action(
        G,
        t,
        initial,
        ops=[None, op],
        pairs=[[], [(1, 0)]],
        sources=sources,
        adjoint=adjoint,
        rule=rule,
    )
    assert report.substeps > 1
    A = g.G.dense()
    C = op.dense()
    if adjoint:
        A, C = A.T, C.T
    big = np.zeros((2 * n + 2, 2 * n + 2))
    big[:n, :n] = big[n : 2 * n, n : 2 * n] = A
    big[n : 2 * n, :n] = C
    big[:n, -2:], big[n : 2 * n, -2:] = sources
    terminal = np.vstack([initial[0], initial[1], np.eye(2)])
    target = expm(t * big) @ terminal
    for k in range(2):
        np.testing.assert_allclose(
            value[k], target[k * n : (k + 1) * n], rtol=1e-9, atol=1e-11
        )


def test_contour_substeps_without_coupling():
    rng = np.random.default_rng(9)
    g = RealGenerator(Engine(benchmark(), (2, 2)), LogLaguerre(6), "P")
    t = 8.0
    B = rng.normal(size=(1, g.size, 3))
    value, report = contour_action(g.canonical, t, B)
    assert report.substeps > 1
    np.testing.assert_allclose(
        value[0], expm(t * g.G.dense()) @ B[0], rtol=1e-9, atol=1e-11
    )


@pytest.mark.parametrize("tau", [1.0, 2.0])
def test_direct_european_contour_at_ordinary_maturity(tau):
    P = benchmark()
    ref = DirectEuropean(Engine(P, 6), log_modes=10).price(100, 95, tau, (0.04, 0.05))
    d = DirectEuropean(Engine(P, 6), log_modes=10, propagation="contour")
    value = d.price(100, 95, tau, (0.04, 0.05))
    assert abs(value.value - ref.value) < 1e-9
    assert d.generator.last_contour.substeps > 1
