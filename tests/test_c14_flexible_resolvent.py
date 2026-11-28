"""Independent C.14 central operator, flexible outer solve and paired factors."""

import numpy as np
import pytest

from joint_heston import Engine, LogLaguerre, benchmark
from joint_heston.numerics.canonical import _fgmres
from joint_heston.pricing.realspace import RealGenerator


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize(
    "method,inner", [("independent", 0.03), ("woodbury", 1e-11), ("woodbury", 0.03)]
)
def test_independent_central_formula_and_full_residual(adjoint, method, inner):
    generator = RealGenerator(
        Engine(benchmark(), (4, 3)), LogLaguerre(4, 8), "Q", stock=True
    )
    A = generator.G.dense()
    G = generator.canonical
    z, time = 3.3 + 2.87j, 0.09
    S = G.shifted(
        z,
        time,
        adjoint,
        method="matrix_free",
        preconditioner=method,
        inner_rtol=inner,
        fallback=False,
    )
    rng = np.random.default_rng(31)
    B = rng.normal(size=(G.n, 2)) + 1j * rng.normal(size=(G.n, 2))
    diffusion = G.A2.T if adjoint else G.A2
    coupled = B.copy()
    for q, plan in zip(G.q, G.matrix_free.plans):
        a, b = plan.bands
        independent = (
            plan.scalar * np.eye(G.n)
            + np.kron(np.eye(len(b.diagonal)), a.dense())
            + np.kron(b.dense(), np.eye(len(a.diagonal)))
        )
        if adjoint:
            independent = independent.conj().T
        coupled += abs(q) ** 2 * np.linalg.solve(
            z * np.eye(G.n) - time * independent, time * diffusion @ B
        )
    np.testing.assert_allclose(S.central_action(B), coupled, atol=2e-13)
    X = rng.normal(size=(G.shape[0], 3)) + 1j * rng.normal(size=(G.shape[0], 3))
    X[:, 1] = 0
    X[:, 2] *= 1e-192
    value = S.solve(X, rtol=1e-12)
    scales = [1, 1, 1e-192]
    A = A.T if adjoint else A
    residual = X / scales - z * (value / scales) + time * A @ (value / scales)
    assert np.all(
        np.linalg.norm(residual, axis=0)
        <= 1.01e-12 * np.linalg.norm(X / scales, axis=0)
    )
    assert S.last_iterations[1] == 0 and max(S.last_iterations) > 1
    assert S.last_preconditioners == (method,) * 3
    assert max(S.last_relative_residuals) <= 1e-12


def test_right_flexible_arnoldi_keeps_distinct_preconditioned_vectors():
    rng = np.random.default_rng(7521)
    A = np.diag(np.geomspace(2, 40, 14)).astype(complex)
    A += 0.3j * rng.normal(size=A.shape)
    b = rng.normal(size=len(A)) + 1j
    iterations = 0

    def changing_preconditioner(v):
        nonlocal iterations
        weights = np.arange(len(A)) + 1
        shift = 0.7 + 0.4j * (-1) ** iterations
        iterations += 1
        return v / (np.diag(A) + shift * weights)

    tol = 1e-12 * np.linalg.norm(b)
    x, count = _fgmres(
        lambda v: A @ v, changing_preconditioner, b, tol, restart=4, cycles=10
    )
    assert count == iterations and count > 4
    assert np.linalg.norm(b - A @ x) <= tol


@pytest.mark.parametrize("adjoint_first", [False, True])
def test_conjugate_adjoint_shares_lu_and_block_inverses(monkeypatch, adjoint_first):
    generator = RealGenerator(Engine(benchmark(), (3, 4)), LogLaguerre(4, 8), "P")
    G = generator.canonical
    z, t = 2 + 1.21j, 0.04
    adj = G.shifted(z.conjugate(), t, True) if adjoint_first else None
    primal = G.shifted(z, t)

    def no_new_inverse(_):
        pytest.fail("Conjugate-adjoint shift allocated a duplicate block inverse")

    monkeypatch.setattr(np.linalg, "inv", no_new_inverse)
    paired = G.shifted(z.conjugate(), t, True)
    if adjoint_first:
        assert paired is adj
    assert primal.adjoint_solver is paired and paired.adjoint_solver is primal
    assert id(primal.inverse) == id(paired.inverse) and primal.schur is paired.schur
    assert G._cache_bytes == primal.nbytes
    B = np.random.default_rng(38).normal(size=(G.shape[0], 3)) + 1j
    H = z * np.eye(len(B)) - t * generator.G.dense()
    for S, op in ((primal, H), (paired, H.conj().T)):
        np.testing.assert_allclose(S.solve(B), np.linalg.solve(op, B), atol=4e-13)
