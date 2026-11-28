"""Matrix-free C.12 Woodbury completion with C.13 one-factor solves."""

import numpy as np
import pytest
from scipy.linalg import expm

from joint_heston import Engine, LogLaguerre, benchmark
from joint_heston.numerics.canonical import CanonicalGenerator
from joint_heston.numerics.structured_exponential import contour_action
from joint_heston.pricing.realspace import RealGenerator


def disallow_dense(*args, **kwargs):
    pytest.fail("Matrix-free path attempted to assemble or invert a variance block")


@pytest.mark.parametrize(
    "measure,stock,weight",
    [("P", False, 1.0), ("P", False, 0.0), ("Q", False, 0.37), ("Q", True, 1.0)],
)
def test_full_native_shifted_residual_in_both_directions(
    monkeypatch, measure, stock, weight
):
    g = RealGenerator(
        Engine(benchmark(), (3, 5)), LogLaguerre(4, 8), measure, stock, 16, weight
    )
    D = g.G.dense()
    monkeypatch.setattr(CanonicalGenerator, "_variance_matrix", disallow_dense)
    monkeypatch.setattr(np, "kron", disallow_dense)
    monkeypatch.setattr(np.linalg, "inv", disallow_dense)
    G = g.canonical.matrix_free
    B = np.random.default_rng(829).normal(size=(g.size, 3)) + 0.52j
    B[:, 1] = 0
    B[:, 2] *= 1e-220
    scale = np.array([1.0, 1.0, 1e-220])
    for adj, A in [(False, D), (True, D.conj().T)]:
        np.testing.assert_allclose(
            G.action(B / scale, adj), A @ (B / scale), atol=3e-12
        )
        z, t = 1.73 + 3.41j, 0.037
        solver = g.canonical.shifted(z, t, adj, method="matrix_free")
        assert solver is G.shifted(z, t, adj)
        x = solver.solve(B, rtol=4e-13) / scale
        residual = B / scale - z * x + t * (A @ x)
        assert np.all(
            np.linalg.norm(residual, axis=0)
            <= 4.2e-13 * np.linalg.norm(B / scale, axis=0)
        )
        np.testing.assert_allclose(
            G.shifted(z, 0, adj).solve(B) / scale, B / scale / z, atol=1e-14
        )
    assert not {"A0", "A1", "A2", "blocks"}.intersection(vars(g.canonical))


def test_full_correlated_central_preconditioner_fallback(monkeypatch):
    g = RealGenerator(Engine(benchmark(), (2, 3)), LogLaguerre(3, 8), "P")
    D = g.G.dense()
    z, t = 3 + 4j, 0.025
    B = np.random.default_rng(139).normal(size=g.size)
    solver = g.canonical.matrix_free.shifted(z, t, True)

    def reject_cheap_preconditioner(_):
        raise ArithmeticError("test the complete correlated correction")

    monkeypatch.setattr(solver, "precondition", reject_cheap_preconditioner)
    monkeypatch.setattr(CanonicalGenerator, "_variance_matrix", disallow_dense)
    x = solver.solve(B)
    np.testing.assert_allclose(
        x, np.linalg.solve(z * np.eye(g.size) - t * D.T, B), rtol=1e-11, atol=1e-14
    )


@pytest.mark.parametrize("adjoint", [False, True])
def test_full_contour_uses_separable_enclosure_and_solves(monkeypatch, adjoint):
    g = RealGenerator(Engine(benchmark(), (2, 3)), LogLaguerre(2, 8), "Q", stock=True)
    A = g.G.dense()
    t = 0.01
    B = np.random.default_rng(393).normal(size=(1, g.size, 1))
    expected = expm(t * (A.T if adjoint else A)) @ B[0]
    monkeypatch.setattr(CanonicalGenerator, "_variance_matrix", disallow_dense)
    monkeypatch.setattr(np, "kron", disallow_dense)
    monkeypatch.setattr(np.linalg, "inv", disallow_dense)
    G = g.canonical.matrix_free
    value, info = contour_action(G, t, B, adjoint=adjoint, rtol=2e-10)
    np.testing.assert_allclose(value[0], expected, atol=2e-10, rtol=2e-10)
    assert info.beta < info.alpha and info.node_evaluations
    # Every numerical-range point, including both imaginary signs, must lie
    # to the left of beta after accounting for the parabolic contour geometry.
    for v in np.eye(g.size) + 0.3j * np.random.default_rng(42).normal(size=A.shape):
        w = t * np.vdot(v, A @ v) / np.vdot(v, v)
        assert w.real + w.imag**2 / (4 * info.alpha) <= info.beta + 1e-12
