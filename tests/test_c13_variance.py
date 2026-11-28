"""Independent C.13 variance projection, sensitivity and boundary checks."""

import numpy as np
import pytest
from scipy.special import gammaln, roots_genlaguerre

from benchmarks.spectral.variance_multiplication import decimal_diagonals
from joint_heston.differentiation.quadrature import multiply_direction
from joint_heston.differentiation.second_order import BasisJet, Jet
from joint_heston.spectral import Basis


def quadrature(n, k, s, delta, t):
    # Independent Gauss–Laguerre integration of a polynomial of degree 2n-2.
    from scipy.special import eval_genlaguerre

    x, w = roots_genlaguerre(n, k + delta - 1)
    a = 1 + s * t
    i = np.arange(n)[:, None]
    norms = (-1.0) ** i * np.exp(0.5 * (gammaln(i + 1) + gammaln(k) - gammaln(k + i)))
    L = norms * eval_genlaguerre(i, k - 1, x / a)
    return (
        (L * w) @ L.T * np.exp(delta * np.log(s) - gammaln(k) - (k + delta) * np.log(a))
    )


def test_gram_high_cutoff_and_shape_derivatives():
    ref = decimal_diagonals((15, 31, 63, 127, 255))
    b = Basis(0.9, 0.02, 256)
    values = b.multiplication_derivatives()
    for j, expected in ref.items():
        actual = np.array([a[j, j] for a in values])
        np.testing.assert_allclose(actual, expected, rtol=4e-12, atol=1e-14)
    L = b.multiplication_factor(0.5)
    np.testing.assert_allclose(L @ L.T, b.R, atol=3e-15)
    np.testing.assert_allclose(values[0], b.R, atol=1e-15)
    assert b.R[-1, -1] == pytest.approx(2.877913297784, abs=5e-13)


@pytest.mark.parametrize(
    "k,t", [(0.2, 1e5), (0.9, 0), (1.4, -10), (5.0, 50), (20.0, 1e3)]
)
def test_shape_scale_connection(k, t):
    b = Basis(k, 0.02, 64)
    for delta in (0, 0.5, 1):
        V = b.multiply(delta, t)
        ref = quadrature(b.n, k, b.s, delta, t)
        assert np.linalg.norm(V - ref) < 5e-12 * np.linalg.norm(ref)
    np.testing.assert_allclose(b.multiply(0, 0), np.eye(64), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(b.multiply(1, 0), b.s * b.J, rtol=5e-14, atol=2e-14)


def test_tilted_jet_with_coupled_moving_shape_scale_and_laplace_node():
    p = np.array([0.91, 0.024, 21.0])
    x, y, xy = (
        np.array([0.3, 0.007, 2.5]),
        np.array([0.13, -0.009, -3.0]),
        np.array([0.07, 0.003, -2.0]),
    )
    d, t = 0.5, p[2]
    k, s, tq = (Jet(*row) for row in np.array([p, y, x, xy]).T)
    b = Basis(p[0], p[1], 8)
    J = BasisJet(k, s, 8).multiply(d, tq)

    def ref(i, j):
        a, b, c = p + i * x + j * y + i * j * xy
        return quadrature(8, a, b, d, c)

    h = 2e-4
    dx = (ref(h, 0) - ref(-h, 0)) / (2 * h)
    dy = (ref(0, h) - ref(0, -h)) / (2 * h)
    dxy = (ref(h, h) - ref(-h, h) - ref(h, -h) + ref(-h, -h)) / (4 * h * h)
    np.testing.assert_allclose(J.v, ref(0, 0), atol=2e-14)
    np.testing.assert_allclose(J.a[1], dy, atol=1e-10)
    np.testing.assert_allclose(J.a[2], dx, atol=1e-10)
    np.testing.assert_allclose(J.a[3], dxy, atol=8e-9)
    value, first = multiply_direction(b, d, t, *x)
    np.testing.assert_allclose(value, J.v, atol=2e-14)
    np.testing.assert_allclose(first, dx, atol=1e-10)


def test_leverage_action_and_variance_commutators():
    rng = np.random.default_rng(68)
    n = 256
    b = Basis(0.9, 0.02, n)
    x = rng.normal(size=(n, 2, 3)) + 1j * rng.normal(size=(n, 2, 3))
    forward = b.leverage_action(x)
    adj = b.leverage_action(x, transpose=True)
    assert not {"R", "D", "P"}.intersection(b.__dict__)
    D, P = b.D, b.P
    assert np.allclose(b.differentiate(x).reshape(n, -1), D @ x.reshape(n, -1))
    np.testing.assert_allclose(forward.reshape(n, -1), P @ x.reshape(n, -1), atol=1e-10)
    np.testing.assert_allclose(adj.reshape(n, -1), P.T @ x.reshape(n, -1), atol=1e-10)
    a, r, d = b.boundary_columns()
    e = np.eye(n)[-1]
    V = b.s * b.J
    for name, op, bulk, expected in [
        ("R", b.R, 0, a * (np.outer(r, e) - np.outer(e, r))),
        ("D", D, -np.eye(n), a * np.outer(d, e)),
        ("P", P, -b.R, a * (np.outer(b.R @ d, e) - np.outer(e, r @ D))),
    ]:
        low, high = b.displacement_factors(name)
        np.testing.assert_allclose(low @ high.T, expected, atol=3e-10)
        error = V @ op - op @ V - bulk - expected
        assert np.linalg.norm(error) < 5e-11 * np.linalg.norm(expected)


def test_complex_laplace_multiplier_and_batched_outer_nodes():
    b = Basis(1.25, 0.02, 24)
    ts = np.array([0, 2.5j, 12 + 0.75j, -3 + 0.125j])
    values = b.multiply(0.5, ts)
    for t, v in zip(ts, values):
        # Use the real Gaussian–Laguerre rule and retain exp(-t v) in the
        # integrand for an independent complex-tilt comparison.
        x, w = roots_genlaguerre(72, b.k + 0.5 - 1)
        L = b.values(b.s * x)
        reference = (
            (L * (w * np.exp(-t * b.s * x)))
            @ L.T
            * np.exp(0.5 * np.log(b.s) - gammaln(b.k))
        )
        np.testing.assert_allclose(v, reference, atol=1e-12)
    with pytest.raises(ValueError, match="integrable"):
        b.multiply(0.5, -1 / b.s + 3j)
