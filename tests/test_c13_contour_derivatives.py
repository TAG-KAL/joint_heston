"""Leibniz multiplicities and common shifts for ordinary higher derivatives."""

from itertools import product
from math import comb, factorial

import numpy as np
import pytest
from scipy.linalg import expm

from joint_heston import Engine, LogLaguerre, benchmark
from joint_heston.direct import Tensor3
from joint_heston.numerics.structured_exponential import contour_derivatives
from joint_heston.pricing.realspace import RealGenerator


@pytest.mark.parametrize("adjoint", [False, True])
def test_multiindex_contour_against_augmented_taylor_exponential(adjoint):
    rng = np.random.default_rng(724)
    engine = Engine(benchmark(), (1, 2))
    g = RealGenerator(engine, LogLaguerre(2), "P")
    G = g.canonical
    time = 0.028
    indices = list(product(range(3), range(2)))
    wanted = [(2, 1), (1, 1), (0, 0)]

    def random_op():
        return Tensor3(
            g.shape, [(0.2, tuple(rng.normal(size=(n, n)) for n in g.shape))]
        )

    ops = {a: random_op() for a in [(1, 0), (0, 1), (1, 1), (2, 0), (2, 1)]}
    initial = {a: rng.normal(size=(g.size, 2)) for a in [(0, 0), (2, 0), (0, 1)]}
    sources = {a: rng.normal(size=(g.size, 2)) for a in [(0, 0), (1, 0), (2, 1)]}
    result, diagnostics = contour_derivatives(
        G, time, wanted, initial, ops, sources=sources, adjoint=adjoint
    )
    assert set(result) == set(wanted)
    assert diagnostics.node_evaluations > 0
    # Independently exponentiate a factorial-normalized Taylor coefficient
    # operator. Each convolution entry here has unit multiplicity.
    n = g.size
    N = n * len(indices)
    augmented = np.zeros((N + 2, N + 2))
    terminal = np.zeros((N + 2, 2))
    terminal[-2:] = np.eye(2)

    def fac(a):
        return factorial(a[0]) * factorial(a[1])

    for i, a in enumerate(indices):
        row = slice(i * n, (i + 1) * n)
        if a in initial:
            terminal[row] = initial[a] / fac(a)
        if a in sources:
            augmented[row, -2:] = sources[a] / fac(a)
        for j, b in enumerate(indices):
            delta = tuple(x - y for x, y in zip(a, b))
            if delta == (0, 0):
                A = g.G.dense()
            elif delta in ops:
                A = ops[delta].dense() / fac(delta)
            else:
                continue
            augmented[row, j * n : (j + 1) * n] = A.T if adjoint else A
    target = expm(time * augmented) @ terminal
    for a in wanted:
        i = indices.index(a)
        np.testing.assert_allclose(
            result[a], target[i * n : (i + 1) * n] * fac(a), rtol=1e-11, atol=2e-12
        )


def test_third_repeated_derivative_of_scalar_potential_and_terminal():
    engine = Engine(benchmark(), 1)
    g = RealGenerator(engine, LogLaguerre(2), "P")
    I = Tensor3(g.shape, [(1.0, tuple(np.eye(n) for n in g.shape))])
    b = np.arange(g.size, dtype=float) + 1
    t = 0.08
    initial = {(0,): b, (1,): 2 * b, (3,): -b}
    values, _ = contour_derivatives(g.canonical, t, [(3,)], initial, {(1,): I})
    target = expm(t * g.G.dense()) @ b * (t**3 + comb(3, 1) * 2 * t**2 - 1)
    np.testing.assert_allclose(values[(3,)], target, rtol=2e-11, atol=2e-13)
    with pytest.raises(ValueError):
        contour_derivatives(g.canonical, t, [(3, -1)], initial, {})
