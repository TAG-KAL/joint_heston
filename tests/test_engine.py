from dataclasses import replace

import numpy as np
from scipy.linalg import expm
from scipy.special import gamma, roots_genlaguerre

from joint_heston import *
from joint_heston.analytical import (
    affine,
    hamiltonian,
    mobius,
    scalar_matrix,
    scalar_propagator,
)
from joint_heston.spectral import Basis, Tensor, finite_response

P = benchmark()
v = np.array([0.028, 0.018])
A = Arguments(z=8j, omega=0.5)
t = 0.04


def test_density_drift_energy():
    u = np.sqrt(v)
    s = P.arr("sigma")
    G = np.array([[u[0], 0, u[1], 0], [0, s[0] * u[0], 0, 0], [0, 0, 0, s[1] * u[1]]])
    h = P.loading(v)
    np.testing.assert_allclose(
        G @ h,
        np.r_[P.premium + P.a * u.prod(), (P.arr("kappa_q") - P.arr("kappa_p")) * v],
    )
    np.testing.assert_allclose(
        h @ np.linalg.solve(P.C, h), u @ P.density_matrices[2] @ u + P.residual(v)
    )


def test_normalization():
    E = Engine(P, 6)
    for z, w, x in [(0, 0, 1), (0, 1, 1), (1, 1, np.exp((P.r - P.q) * t))]:
        assert abs(E.evaluate(Arguments(z=z, omega=w), t, v).value - x) < 1e-14
    assert E._density is None


def test_scalar_and_symplectic():
    c = coefficients(P, A)
    H, *_ = hamiltonian(P, c)
    J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    np.testing.assert_allclose(H.T @ J + J @ H, 0, atol=1e-14)
    M = expm(t * H)
    np.testing.assert_allclose(M.T @ J @ M, J, atol=1e-13)
    S, _ = mobius(M, np.zeros((2, 2)))
    np.testing.assert_allclose(S, S.T, atol=1e-13)
    np.testing.assert_allclose(
        scalar_propagator(0.2, c.b[0], c.c[0], t),
        expm(t * scalar_matrix(0.2, c.b[0], c.c[0])),
        atol=1e-13,
    )


def test_basis_projection():
    b = Basis(1.4, 0.02, 12)
    d = -3 + 2j
    x, w = roots_genlaguerre(64, b.k - 0.5)
    q = (b.values(b.s * x) * w) @ np.exp(d * b.s * x) * np.sqrt(b.s) / gamma(b.k)
    np.testing.assert_allclose(b.project(d, 0.5), q, atol=2e-14)
    np.testing.assert_allclose(b.multiply(0, 0), np.eye(b.n), atol=1e-13)


def test_matrix_free_and_response():
    E = Engine(P, 5, density_nodes=24)
    _c, (G, R, C, _) = E.operators(A)
    X = E.initial(A.p)
    g = G.dense()
    np.testing.assert_allclose(
        G.action(X).ravel(order="F"), g @ X.ravel(order="F"), atol=1e-13
    )
    W = finite_response(G, R, C, X, t)
    np.testing.assert_allclose(W, G.propagate(X, t) - R.propagate(X, t), atol=2e-12)
    y = np.arange(25).reshape(5, 5) + 1j
    np.testing.assert_allclose(
        np.vdot(y, G.action(X)), np.vdot(G.adjoint(y), X), atol=1e-12
    )


def test_density_projection_equal_scale_constant():
    E = Engine(P, 4, density_nodes=48)
    R = Tensor((4, 4), E.density).dense()
    k = P.arr("k")
    s = P.factor1.s
    _, _, _, M, H = P.density_matrices
    # Beta angular expectation, independent Gamma radial mean of inverse T.
    from scipy.special import beta

    eu = np.array(
        [
            [k[0] / k.sum(), beta(k[0] + 0.5, k[1] + 0.5) / beta(*k)],
            [beta(k[0] + 0.5, k[1] + 0.5) / beta(*k), k[1] / k.sum()],
        ]
    )
    exact = 2 * P.premium * np.sum(M * eu) + P.premium**2 * np.sum(H * eu) / (
        s * (k.sum() - 1)
    )
    np.testing.assert_allclose(R[0, 0], exact, atol=1e-11)
    np.testing.assert_allclose(R, R.T, atol=1e-12)


def test_tangents():
    E = Engine(P, 5, 24)
    _val, d, dd = argument_tangents(E, A, t, v, "omega")
    h = 1e-4
    f = lambda w: E.evaluate(replace(A, omega=w), t, v, "full").value
    np.testing.assert_allclose(d, (f(0.5 + h) - f(0.5 - h)) / (2 * h), atol=1e-8)
    np.testing.assert_allclose(
        dd, (f(0.5 + h) - 2 * f(0.5) + f(0.5 - h)) / h**2, atol=1e-6
    )


def test_reduced_full_rank_and_stationary():
    E = Engine(P, 6)
    E.train([(Arguments(z=4j), t), (Arguments(z=8j, omega=1), t)], 6)
    a = E.evaluate(Arguments(z=6j), t, v)
    b = E.evaluate(Arguments(z=6j), t, v, "reduced")
    np.testing.assert_allclose(a.value, b.value, atol=1e-12)
    p, _bs, res = stationary(P, 12)
    assert res < 1e-9
    assert p[0, 0] == 1 and p[1, 1] > 0
    assert np.all(p[0, 1:] == 0)


def test_decoupled_and_contour():
    p = replace(P, a=0, b=0, c12=0, c21=0)
    E = Engine(p, 5)
    a = Arguments(z=3j, omega=1)
    x = E.evaluate(a, t, v)
    assert x.method == "exact_affine"
    assert abs(x.value - E.evaluate(replace(a, z=-3j), t, v).value.conjugate()) < 1e-13
    assert certify(P, Arguments(xi=100), t, v).status == "PROVEN_DIVERGENT"


def test_variance_and_funding():
    E = Engine(P, 6)
    assert variance_swap(E, t, v) > 0
    np.testing.assert_allclose(implied_funding(P, (0.01, 0, 0)), [P.r - P.q, 0, 0, 0])
    assert perp_price(100, v, (0, 0, 0)) == 100


def test_structural_gradient_all_coordinates():
    from joint_heston.structural import from_natural, natural_vector, structural_tangent

    E = Engine(P, 5)
    x = natural_vector(P)
    A = Arguments(z=3j, omega=1, p=(0.4, -0.2), xi=0.1)
    for i in range(19):
        e = np.eye(19)[i]
        h = 1e-5 * max(abs(x[i]), 0.02)
        _val, dy = structural_tangent(E, A, t, v, e)
        f = lambda X: Engine(from_natural(P, X), 5).evaluate(A, t, v, "full").value
        np.testing.assert_allclose(
            dy,
            (f(x + h * e) - f(x - h * e)) / (2 * h),
            rtol=2e-5,
            atol=1e-7,
            err_msg=f"coordinate {i}",
        )


def test_adjoint_gradient():
    from scipy.linalg import expm_frechet

    from joint_heston.differentiation import finite_adjoint_gradient

    rng = np.random.default_rng(24)
    G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    D = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    x = rng.normal(size=4) + 1j * rng.normal(size=4)
    g = rng.normal(size=4) + 1j * rng.normal(size=4)
    expected = np.real(np.vdot(g, expm_frechet(t * G, t * D, compute_expm=False) @ x))
    np.testing.assert_allclose(
        finite_adjoint_gradient(G, [D], x, g, t), [expected], atol=1e-13
    )


def test_return_jet():
    from joint_heston.differentiation import return_jet

    E = Engine(P, 5, 24)
    j = return_jet(E, A, t, v, 4)
    x = argument_tangents(E, A, t, v, "z")
    np.testing.assert_allclose(j[:3], x, atol=1e-12)


def test_rational_continuum_source():
    from joint_heston.spectral import density_source

    E = Engine(P, 4, 24)
    X = E.initial((0, 0))
    R = Tensor((4, 4), E.density)
    np.testing.assert_allclose(
        density_source(P, E.bases, (0, 0), 24), R.action(X), atol=1e-11
    )


def test_filter_and_option():
    from joint_heston.filtering import observation_matrix, update

    p = replace(P, a=0, b=0, c12=0, c21=0)
    E = Engine(p, 5)
    c = european(E, 100, 100, 0.15, v, cutoff=100, nodes=48)
    put = european(E, 100, 100, 0.15, v, kind="put", cutoff=100, nodes=48)
    assert 0 < c < 100
    np.testing.assert_allclose(
        c - put, 100 * np.exp(-p.q * 0.15) - 100 * np.exp(-p.r * 0.15), atol=1e-12
    )
    E2 = Engine(P, 3)
    x = np.zeros(9)
    x[0] = 1
    A = observation_matrix(E2, 0, 0.04, cutoff=80, nodes=32)
    y, ll = update(x, A)
    assert y[0] == 1 and np.isfinite(ll)


def test_restricted_model_and_exact_cir_marginal():
    p = P.restricted()
    assert p.premium == 0
    assert abs(p.m + p.chi_q - (p.r - p.q)) < 1e-14
    e = Engine(p, 6)
    a = Arguments(z=2j, omega=0.5)
    assert np.isfinite(e.evaluate(a, t, v).value)
    assert e._density is None
    f = p.factor1
    d = -3.0
    c = coefficients(p, Arguments(p=(d, 0)))
    C, D = affine(p, c, (d, 0), t)
    dec = np.exp(-f.kappa_p * t)
    den = 1 - f.s * d * (1 - dec)
    exact = den ** (-f.k) * np.exp(d * dec * v[0] / den)
    np.testing.assert_allclose(np.exp(C + D @ v), exact, atol=1e-13)


def test_signed_certificate_and_density_convexity():
    from joint_heston.model import normalized_correlation

    c = normalized_correlation([0.5, -0.4, 0.3, 0.6, -0.9, 0.2])
    assert np.linalg.eigvalsh(c)[0] > 0
    np.testing.assert_allclose(np.diag(c), 1)
    assert certify(P, Arguments(z=2, omega=1), 1.0, v).certified
    e = Engine(P, 8, 32)
    ys = [
        e.evaluate(Arguments(omega=w), t, v).value.real for w in (0, 0.25, 0.5, 0.75, 1)
    ]
    assert all(0 < y <= 1 + 1e-12 for y in ys)
    assert np.min(np.diff(np.log(ys), 2)) >= -1e-7
