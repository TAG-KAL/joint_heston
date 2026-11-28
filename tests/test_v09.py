"""Algebraic equivalence and dispatch checks for the performance release."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, aslinearoperator
from scipy.special import roots_hermitenorm

from joint_heston import (
    Arguments,
    Engine,
    JointCalibration,
    MarketData,
    Option,
    Quote,
    benchmark,
)
from joint_heston.differentiation.direct_second import jump_jet, translation_second
from joint_heston.differentiation.real_jets import RealJet
from joint_heston.differentiation.second_order import Jet
from joint_heston.direct import LogLaguerre, Tensor3
from joint_heston.numerics.taylor import taylor_action
from joint_heston.spectral import generators
from joint_heston.statistics.jets import Series


def test_grouped_actions_match_original_kronecker_order():
    rng = np.random.default_rng(9)
    for shape in ((2, 3, 5), (6, 7, 11), (8, 9, 7)):
        a, b, c = [rng.normal(size=(n, n)) for n in shape]
        i, j, k = [np.eye(n) for n in shape]
        terms = [
            (0.5, (a, b, c)),
            (2.0, (i, j, c.copy())),
            (-0.25, (i, b, c)),
            (1.0, (a, j, k)),
            (-0.75, (i, j, k)),
            (1.0, (a * 0, j, k)),
        ]
        G = Tensor3(shape, terms)
        reference = sum(q * np.kron(C, np.kron(B, A)) for q, (A, B, C) in terms)
        X = rng.normal(size=(G.size, 8))[:, ::2]
        for adj in (False, True):
            expected = (reference.T if adj else reference) @ X
            np.testing.assert_allclose(G.batch_action(X, adj), expected, atol=2e-13)
            np.testing.assert_allclose(
                G.action(X[:, 0], adj), expected[:, 0], atol=2e-13
            )
        np.testing.assert_allclose(G.trace, np.trace(reference))


def test_dense_threshold_and_affine_source_adjoint():
    rng = np.random.default_rng(5)
    for n in (384, 385):
        G = Tensor3((1, 1, n), [(1.0, (np.eye(1), np.eye(1), np.diag(np.arange(n))))])
        source = rng.normal(size=n)
        x = rng.normal(size=(n + 1, 3))
        affine = G.affine_operator(source)
        assert isinstance(G.operator(), LinearOperator) == (n > 384)
        assert isinstance(affine, LinearOperator) == (n > 384)
        reference = np.zeros((n + 1, n + 1))
        reference[:n, :n] = G.dense()
        reference[:n, n] = source
        np.testing.assert_allclose(affine @ x, reference @ x)
        np.testing.assert_allclose(affine.T @ x, reference.T @ x)


def test_reachable_taylor_blocks_with_seeded_derivative_and_multiple_rhs():
    # x derivatives propagate a nonzero y seed to xy and xxy, but not to y^2.
    ring = Series((2, 2))
    rng = np.random.default_rng(2)
    for n in (2, 128, 129):
        rates = rng.uniform(-2, 0, n)
        diag = np.diag(rates)
        ix = ring.lookup[(1, 0)]
        blocks = {0: diag, ix: np.diag(rates**2)}
        init = np.zeros((ring.n, n, 2))
        init[0] = rng.normal(size=(n, 2))
        init[ring.lookup[(0, 1)]] = rng.normal(size=(n, 2))
        used = []

        def block(i, dense, blocks=blocks, used=used):
            used.append(dense)
            return blocks[i] if dense else aslinearoperator(blocks[i])

        result = taylor_action(
            ring.pairs,
            init,
            0.1,
            [i in blocks for i in range(ring.n)],
            block,
            rates.sum(),
        )
        assert used == [6 * n <= 768] * 2
        for k, (x, y) in enumerate(ring.idx):
            factor = np.exp(0.1 * rates) * (0.1 * rates**2) ** x / (2 if x == 2 else 1)
            expected = factor[:, None] * init[ring.lookup[(0, y)]]
            np.testing.assert_allclose(result[k], expected, atol=2e-14)


def test_density_projection_matches_separable_full_adjoint_and_reduction():
    E = Engine(benchmark(), 4, density_nodes=8)
    for endpoint in (0, 1):
        E.operators(Arguments(omega=endpoint))
        assert E._density_matrix is None and E._density is None
    rng = np.random.default_rng(11)
    X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = np.linalg.qr(X.real)[0][:, :2]
    for w in (0.3, 0.7 + 0.1j):
        c, ops = E.operators(Arguments(omega=w, z=0.13j))
        ref = generators(E.params, c, E.bases, E.density)
        for A, B in zip(ops[:3], ref[:3]):
            np.testing.assert_allclose(A.action(X), B.action(X), atol=2e-13)
            np.testing.assert_allclose(A.adjoint(X), B.adjoint(X), atol=2e-13)
            np.testing.assert_allclose(A.dense(), B.dense(), atol=2e-13)
            np.testing.assert_allclose(A.trace, B.trace)
            np.testing.assert_allclose(A.reduce(U, U).dense(), B.reduce(U, U).dense())
        assert ops[0]._density_matrix is E._density_matrix is ops[2]._density_matrix
    limit = Engine(benchmark(), 24, density_nodes=4)
    assert limit.density_projection(0.2)[1].nbytes == 24**4 * 8
    large = Engine(benchmark(), 25, density_nodes=4)
    assert large.density_projection(0.2)[1] is None


def test_gaussian_moments_match_direct_quadrature_for_mixed_directions():
    log = LogLaguerre(5, 7.0, "hermite")
    mu, sig = Jet(-0.04, 0.7, -0.1, 0.15), Jet(0.12, 0.5, 0.3, -0.2)
    z, w = roots_hermitenorm(16)
    expected = np.zeros((4, log.dim, log.dim))
    for x, wt in zip(z, w / np.sqrt(2 * np.pi)):
        y = mu + x * sig
        D = log.translate_derivative(y.v)
        D2 = translation_second(log, y.v)
        expected += wt * np.stack(
            (
                log.translate(y.v),
                D * y.a[1],
                D * y.a[2],
                D * y.a[3] + D2 * y.a[1] * y.a[2],
            )
        )
    np.testing.assert_allclose(jump_jet(log, mu, sig, 16).a, expected, atol=2e-13)
    cached = log.gaussian_moments(mu.v, sig.v, 16)
    assert cached is log.gaussian_moments(mu.v, sig.v, 16)
    assert cached is not log.gaussian_moments(np.nextafter(mu.v, 0.0), sig.v, 16)


def test_static_hessian_shares_only_compatible_payoffs(monkeypatch):
    V = (0.028, 0.018)
    contracts = [Option(k, 0.1, "put") for k in (90, 100, 110)]
    contracts.extend(
        [
            Option(95, 0.15, "put"),
            Option(100, 0.1),
            Option(100, 0.1, "put", "cash_digital", 2),
            Option(100, 0),
        ]
    )
    quotes = tuple(Quote(c, 100 + i, V, 2.0, 0.8) for i, c in enumerate(contracts))
    cov = 0.03 * np.ones((len(quotes), len(quotes))) + np.eye(len(quotes))
    cal = JointCalibration(
        benchmark(),
        MarketData(quotes=quotes, static_covariance=cov),
        n=3,
        pricing_settings={"log_modes": 7, "quad_nodes": 48, "jump_nodes": 16},
    )
    calls = []
    original = RealJet.european_coefficients

    def record(self, solver, contract, *args):
        calls.append((contract.kind, contract.payoff, contract.maturity))
        return original(self, solver, contract, *args)

    monkeypatch.setattr(RealJet, "european_coefficients", record)
    name = "log_kappa_q1"
    H = cal.curvature(free=[name], method="analytic")
    # Put-call parity prices the vanilla call from the 0.1 cash put field.
    assert len(calls) == len(set(calls)) == 3
    x = cal.chart.encode(cal.model)
    d = np.eye(len(x))[cal.chart.names.index(name)] * 3e-4
    lo, mid, hi = [cal.evaluate(cal.chart.decode(z)).loss for z in (x - d, x, x + d)]
    np.testing.assert_allclose(
        H.matrix[0, 0], (lo - 2 * mid + hi) / (3e-4) ** 2, atol=2e-5
    )
