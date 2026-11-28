"""Canonical variance bands and pivoted Sylvester solves of Volume C.13."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import norm

from joint_heston import Arguments, Engine, benchmark
from joint_heston.model import coefficients
from joint_heston.spectral.canonical_bands import CanonicalBands, ladder_coefficients
from joint_heston.spectral.tensor import Tensor, generators


@pytest.mark.parametrize("n", [1, 2, 16])
def test_canonical_lie_projection_and_shifted_diagnostics(n):
    engine = Engine(benchmark(), n)
    f, basis = engine.params.factor1, engine.bases[0]
    b, c = -3 + 1.4j, -2 - 6j
    modes = np.arange(n)
    bands = CanonicalBands.from_factor(f, b, c, n)
    ref = -np.diag(modes) * f.kappa_p + (b + f.kappa_p) * basis.T + c * f.s * basis.J
    k0, weights = ladder_coefficients(f.k, n)
    plus = np.diag(weights[:-1], -1)
    defect = np.zeros((n, n))
    defect[-1, -1] = weights[-1] ** 2
    np.testing.assert_allclose(
        plus.T @ plus - plus @ plus.T, 2 * np.diag(k0) - defect, atol=2e-13
    )
    np.testing.assert_allclose(bands.sparse().toarray(), ref, atol=1e-13)
    z = 2 + 5j
    H = z * np.eye(n) - ref
    shifted = bands.shifted(z)
    rhs = np.column_stack([modes + 3j, modes + 2])
    for trans, Ht in [("N", H), ("T", H.T), ("C", H.conj().T)]:
        np.testing.assert_allclose(
            shifted.solve(rhs, trans), np.linalg.solve(Ht, rhs), atol=2e-13
        )
    np.testing.assert_allclose(shifted.slogdet(), np.linalg.slogdet(H), atol=1e-13)
    np.testing.assert_allclose(
        shifted.resolvent00(), np.linalg.inv(H)[0, 0], atol=2e-13
    )


def test_zero_diagonal_pivots_and_singular_rejection():
    bands = CanonicalBands(np.array([1j]), np.zeros(2), np.array([2.0]))
    op = bands.shifted(0)
    H = -bands.dense()
    np.testing.assert_allclose(op.solve(np.eye(2)), np.linalg.inv(H))
    np.testing.assert_allclose(op.slogdet(), np.linalg.slogdet(H))
    assert op.resolvent00() == 0
    with pytest.raises(np.linalg.LinAlgError):
        CanonicalBands(np.zeros(2), np.zeros(3), np.zeros(2)).shifted(0)


@pytest.mark.parametrize("method", ["schur", "tridiagonal"])
@pytest.mark.parametrize("shape,omega", [((2, 5), 0), ((6, 3), 1), ((4, 4), 0.4)])
def test_complete_and_independent_sylvester_solve(method, shape, omega):
    engine = Engine(benchmark(), shape, density_nodes=10)
    args = Arguments(z=20j, omega=omega, xi=0.03, gamma=(0.01, -0.03, 0.02))
    op = engine.variance_resolvent(args, method)
    assert op is engine.variance_resolvent(replace(args, p=(1j, 0)), method)
    assert engine._density_matrix is None
    full, independent, _, _ = engine.operators(args)[1]
    rng = np.random.default_rng(123)
    rhs = rng.normal(size=(*shape, 2, 2)) + 1j * rng.normal(size=(*shape, 2, 2))
    for shift in (150 + 200j, 5 - 13j):
        solved = op.shifted(shift)
        assert solved is op.shifted(shift)
        for only_ref, tensor in ((True, independent), (False, full)):
            H = shift * np.eye(op.size) - tensor.dense()
            for transform, settings in [
                (H, {}),
                (H.T, {"transpose": True}),
                (H.conj().T, {"adjoint": True}),
            ]:
                val = solved.solve(rhs, independent=only_ref, rtol=5e-12, **settings)
                flat = val.reshape(op.size, -1, order="F")
                b = rhs.reshape(op.size, -1, order="F")
                np.testing.assert_allclose(
                    flat, np.linalg.solve(transform, b), rtol=3e-11, atol=1e-12
                )
                assert (
                    np.max(
                        np.linalg.norm(transform @ flat - b, axis=0)
                        / np.linalg.norm(b, axis=0)
                    )
                    <= 5.1e-12
                )


def test_matrix_free_resolvent_includes_density_without_dense_projection(monkeypatch):
    engine = Engine(benchmark(), (32, 24), density_nodes=12)
    args = Arguments(z=180j, omega=0.4)

    def disallow(*args):
        pytest.fail("Structured resolvent assembled a two-factor matrix")

    monkeypatch.setattr(Tensor, "dense", disallow)
    monkeypatch.setattr(Engine, "density_projection", disallow)
    op = engine.variance_resolvent(args, "tridiagonal")
    assert op.coupled and engine._density_matrix is None
    B = np.random.default_rng(810).normal(size=op.shape)
    rhs = B[:, :, None] * [1e-170, 0, 1e150]
    solver = op.shifted(150 + 200j)
    v = solver.solve(rhs, iteration="neumann")
    c = coefficients(engine.params, args)
    A = generators(engine.params, c, engine.bases, engine.density)[0]
    for i, scale in ((0, 1e-170), (2, 1e150)):
        unit = v[:, :, i] / scale
        assert norm(solver.shift * unit - A.action(unit) - B) / norm(B) < 1.1e-11
    assert not np.any(v[:, :, 1])
    assert len(solver.last_iterations) == 3
    assert max(solver.last_relative_residuals) <= 1e-11
