"""C.13.18 propagation wiring: variance contour derivatives, exact separable
Taylor rings, the default Engine derivative propagation and level-batched
contour hierarchies."""

import numpy as np
import pytest
from scipy.linalg import expm

from joint_heston import Arguments, Engine, LogLaguerre, benchmark
from joint_heston.differentiation import matched, second_order
from joint_heston.differentiation.general import generator_direction
from joint_heston.differentiation.propagation import FIRST_ORDER_PAIRS
from joint_heston.numerics.structured_exponential import contour_action
from joint_heston.numerics.variance_exponential import (
    _kronecker_sum,
    separable_taylor,
    variance_derivatives,
)
from joint_heston.pricing.realspace import RealGenerator

V = (0.028, 0.018)


def _dense_ring(pairs, ops, initial, t):
    initial = np.asarray(initial, complex)
    K, shape, n = len(initial), initial.shape[1:], initial[0].size
    M = np.zeros((K * n, K * n), complex)
    for k, ps in enumerate(pairs):
        for i, j in ps:
            M[k * n : (k + 1) * n, j * n : (j + 1) * n] += ops[i].dense()
    y = expm(t * M) @ np.concatenate([x.ravel(order="F") for x in initial])
    return np.stack([a.reshape(shape, order="F") for a in y.reshape(K, n)])


ARGS = Arguments(z=3j, omega=0.4, xi=0.1)


def _setup(n=(3, 4), args=ARGS):
    E = Engine(benchmark(), n, density_nodes=8)
    _, (full, ref, _, _) = E.operators(args)
    full_d, _, _, _, ref_d = generator_direction(E, args, np.eye(19)[2])
    X = E.initial((0.1, -0.2)).astype(complex)
    dX = np.random.default_rng(3).normal(size=X.shape) * 0.1
    return E, args, full, ref, full_d, ref_d, X, dX


def test_variance_contour_derivatives_match_augmented_exponential():
    E, args, full, _, full_d, _, X, dX = _setup()
    t = 0.2
    values, info = variance_derivatives(
        E.variance_resolvent(args), t, [(0,), (1,)], {(0,): X, (1,): dX}, {(1,): full_d}
    )
    target = _dense_ring(FIRST_ORDER_PAIRS, [full, full_d], [X, dX], t)
    assert info.node_evaluations > 0
    for k, a in enumerate([(0,), (1,)]):
        np.testing.assert_allclose(values[a], target[k], rtol=1e-11, atol=1e-13)
    with pytest.raises(ValueError):
        variance_derivatives(
            E.variance_resolvent(args), t, [(1,)], {(1,): dX}, {(1,): full_d}
        )


def test_separable_taylor_is_exact_for_the_independent_reference():
    _, _, _, ref, _, ref_d, X, dX = _setup()
    t = 0.3
    actual = separable_taylor(FIRST_ORDER_PAIRS, [ref, ref_d], [X, dX], t)
    target = _dense_ring(FIRST_ORDER_PAIRS, [ref, ref_d], [X, dX], t)
    np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-14)
    full = _setup()[2]
    assert separable_taylor(FIRST_ORDER_PAIRS, [full, ref_d], [X, dX], t) is None


@pytest.mark.parametrize("n", [3, (15, 14)])
def test_engine_derivatives_match_dense_ring_reference(monkeypatch, n):
    # (15, 14) exceeds the dense limit for the second-order ring (Krylov path),
    # which previously raised in numerics.taylor for real probe vectors.
    E = Engine(benchmark(), n, density_nodes=8)
    args, t = Arguments(z=3j, omega=0.4, xi=0.1), 0.25
    d, e = np.eye(19)[[2, 5]]
    actual = E.second(args, t, V, d, e)
    first = E.sensitivity(args, t, V, direction=d)

    def reference(pairs, ops, initial, time, independent):
        return _dense_ring(pairs, ops, initial, time)

    monkeypatch.setattr(second_order, "ring_propagate", reference)
    monkeypatch.setattr(matched, "ring_propagate", reference)
    target = E.second(args, t, V, d, e)
    target_first = E.sensitivity(args, t, V, direction=d)
    for x, y in [
        (actual.value, target.value),
        (actual.first_x, target.first_x),
        (actual.first_y, target.first_y),
        (actual.mixed, target.mixed),
        (first.derivative, target_first.derivative),
        (first.value, actual.value),
    ]:
        assert abs(x - y) <= 1e-11 * abs(y)


def test_sensitivity_agrees_with_previous_krylov_tangent():
    _, _, full, ref, full_d, ref_d, X, dX = _setup(n=6)
    t = 0.25
    for G, dG in ((full, full_d), (ref, ref_d)):
        y, dy = matched.tangent_action(
            G.linear(), dG.linear(), X.ravel(order="F"), dX.ravel(order="F"), t
        )
        new = matched.ring_propagate(FIRST_ORDER_PAIRS, [G, dG], [X, dX], t, G is ref)
        np.testing.assert_allclose(new[0].ravel(order="F"), y, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(new[1].ravel(order="F"), dy, rtol=1e-12, atol=1e-15)


def test_contour_hierarchy_levels_share_one_solve_per_node(monkeypatch):
    g = RealGenerator(Engine(benchmark(), (1, 2)), LogLaguerre(2), "P")
    rng = np.random.default_rng(9)
    seed = rng.normal(size=(5, g.size, 2))
    from joint_heston.direct import Tensor3

    op = Tensor3(g.shape, [(0.2, tuple(rng.normal(size=(m, m)) for m in g.shape))])
    # Components 1-2 depend on 0; components 3-4 depend on 1-2: three levels.
    pairs = [[], [(1, 0)], [(1, 0)], [(1, 1), (1, 2)], [(1, 2)]]
    calls = []
    shifted = type(g.canonical.shifted(5.0 + 1j, 0.03))
    ordinary = shifted.solve_modes

    def counted(self, b, rtol=5e-14):
        calls.append(b.shape[-1])
        return ordinary(self, b, rtol)

    monkeypatch.setattr(shifted, "solve_modes", counted)
    values, info = contour_action(g.canonical, 0.03, seed, ops=[None, op], pairs=pairs)
    assert len(calls) == 3 * info.node_evaluations
    assert sorted(set(calls)) == [2, 4]
    # Sequential augmented reference.
    n = g.size
    M = np.zeros((5 * n, 5 * n))
    A, B = g.G.dense(), op.dense()
    for k, ps in enumerate(pairs):
        M[k * n : (k + 1) * n, k * n : (k + 1) * n] = A
        for _, j in ps:
            M[k * n : (k + 1) * n, j * n : (j + 1) * n] += B
    target = (expm(0.03 * M) @ seed.reshape(5 * n, 2)).reshape(5, n, 2)
    np.testing.assert_allclose(values, target, rtol=1e-10, atol=1e-12)


def test_kronecker_sum_keeps_a_complex_scalar_with_real_bands():
    matrix = _kronecker_sum(np.eye(2), np.eye(3), 0.5j)
    np.testing.assert_allclose(np.diag(matrix), 2 + 0.5j)
