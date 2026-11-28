import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from joint_heston import Arguments, Engine, benchmark
from joint_heston.filtering import observation_matrix
from joint_heston.spectral import Tensor, finite_response
from joint_heston.spectral.tensor import compress_terms, separable_propagate

ARGS = Arguments(z=8j, omega=0.4, p=(-0.4, -0.1))


def _rel(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def test_density_compression_preserves_operator_and_falls_back():
    engine = Engine(benchmark(), 25, density_nodes=12)
    raw = Tensor(engine.variance_shape, engine.density)
    terms, matrix = engine.density_projection(0.3)
    assert matrix is None and len(terms) < len(engine.density)
    assert engine.density_projection(0.7)[0] is terms
    X = np.random.default_rng(1).normal(size=engine.variance_shape)
    small = Tensor(engine.variance_shape, terms)
    assert _rel(small.action(X), raw.action(X)) < 1e-13
    assert _rel(small.adjoint(X), raw.adjoint(X)) < 1e-13
    rng = np.random.default_rng(2)
    full_rank = [(1.0, rng.normal(size=(2, 2)), rng.normal(size=(3, 3)))]
    assert compress_terms(full_rank, (2, 3)) == full_rank


def test_separable_independent_semigroup_matches_two_factor_action():
    engine = Engine(benchmark(), 6)
    c, (_, ref, _, G) = engine.operators(ARGS)
    X = engine.initial(ARGS.p)
    assert ref.separable() is not None
    expected = expm_multiply(
        0.3 * ref.linear(), X.ravel(order="F"), traceA=0.3 * ref.trace
    ).reshape(X.shape, order="F")
    np.testing.assert_allclose(ref.propagate(X, 0.3), expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        separable_propagate(G[0], G[1], c.j, X, 0.3), expected, rtol=1e-13, atol=0
    )
    assert engine.operators(ARGS)[1][0].separable() is None


def test_finite_response_matches_block_triangular_exponential():
    engine = Engine(benchmark(), 4)
    _, (full, ref, cross, _) = engine.operators(ARGS)
    X = engine.initial(ARGS.p)
    n = X.size
    block = np.block([[ref.dense(), np.zeros((n, n))], [cross.dense(), full.dense()]])
    expected = (expm(0.2 * block) @ np.r_[X.ravel(order="F"), np.zeros(n)])[n:]
    W = finite_response(full, ref, cross, X, 0.2)
    np.testing.assert_allclose(W.ravel(order="F"), expected, rtol=1e-12, atol=1e-15)


def test_reduce_keeps_dense_only_density_projection():
    engine = Engine(benchmark(), 4, density_nodes=8)
    terms, matrix = engine.density_projection(1)
    shape = engine.variance_shape
    with_terms = Tensor(shape, [], 0.4, terms, matrix)
    dense_only = Tensor(shape, [], 0.4, density_matrix=matrix)
    U = np.linalg.qr(np.random.default_rng(4).normal(size=(4, 4)))[0][:, :3]
    np.testing.assert_allclose(
        dense_only.reduce(U, U).dense(), with_terms.reduce(U, U).dense(), atol=1e-14
    )


def test_cached_observation_kernel_matches_direct_quadrature():
    from scipy.special import roots_legendre

    engine = Engine(benchmark(), 3)
    x, w = roots_legendre(6)
    for r in (0.0, 0.004, -0.01):
        expected = sum(
            a
            * np.real(
                np.exp(-1j * u * r)
                * expm(0.03 * engine.operators(Arguments(z=1j * u))[1][0].dense())
            )
            / np.pi
            for u, a in zip((x + 1) * 20, w * 20)
        )
        actual = observation_matrix(engine, r, 0.03, cutoff=40, nodes=6)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
