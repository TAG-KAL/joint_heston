"""C.8 / C.11 closed forms: scalar log branch, Riccati horizon, symplectic bulk."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from joint_heston import Arguments, benchmark, coefficients
from joint_heston.admissibility import riccati_horizon
from joint_heston.analytical import ReferenceError, affine, bulk, hamiltonian
from joint_heston.analytical.mobius import _scaled_hyperbolics, scalar_solution
from joint_heston.model.parameters import Factor


def _scalar_ode(alpha, b, c, p, t):
    """D' = alpha D^2 + b D + c, (log y)' = -alpha D: a branch-free reference."""

    def rhs(_, u):
        return [alpha * u[0] ** 2 + b * u[0] + c, -alpha * u[0]]

    sol = solve_ivp(
        rhs, (0, t), [complex(p), 0j], method="DOP853", rtol=1e-13, atol=1e-13
    )
    assert sol.success
    return sol.y[0, -1], sol.y[1, -1]


def _random_scalar(rng):
    alpha = rng.uniform(0.01, 2.0)
    z = complex(rng.uniform(-3, 3), rng.normal(0, 40))
    b = rng.uniform(-0.8, 0.8) * z - rng.uniform(0.1, 8)
    return alpha, b, 0.5 * z * (z - 1), complex(rng.normal(0, 1), rng.normal(0, 3))


def test_scalar_log_branch_matches_ode_over_many_windings():
    rng = np.random.default_rng(2026)
    for _ in range(40):
        alpha, b, c, p = _random_scalar(rng)
        t = 10 ** rng.uniform(-2, 1.3)
        D, logy = scalar_solution(alpha, b, c, p, t)
        D_ref, logy_ref = _scalar_ode(alpha, b, c, p, t)
        assert abs(logy - logy_ref) <= 1e-9 * max(1, abs(logy_ref))
        assert abs(D - D_ref) <= 1e-9 * max(1, abs(D_ref))


def test_scalar_log_branch_generic_complex_and_small_discriminant():
    rng = np.random.default_rng(7)
    for i in range(30):
        alpha = rng.uniform(0.05, 1.5)
        b = complex(rng.normal(0, 4), rng.normal(0, 15))
        c = complex(rng.normal(0, 15), rng.normal(0, 40))
        if i % 3 == 0:  # nearly double root, |d t| tiny
            c = b * b / (4 * alpha) * (1 + 1e-13j)
        p = complex(rng.normal(0, 2), rng.normal(0, 2))
        t = rng.uniform(0.01, 4)
        D, logy = scalar_solution(alpha, b, c, p, t)
        D_ref, logy_ref = _scalar_ode(alpha, b, c, p, t)
        assert abs(logy - logy_ref) <= 1e-9 * max(1, abs(logy_ref))
        assert abs(D - D_ref) <= 1e-9 * max(1, abs(D_ref))


def test_scalar_solution_raises_on_poles():
    rng = np.random.default_rng(3)
    for _ in range(20):
        alpha = rng.uniform(0.05, 1)
        b = complex(rng.normal(0, 3), rng.normal(0, 10))
        c = complex(rng.normal(0, 10), rng.normal(0, 30))
        ts = rng.uniform(0.05, 2)
        _, ch, sh, _ = _scaled_hyperbolics(alpha, b, c, ts)
        p = complex((ch / sh - b / 2) / alpha)  # complex pole exactly at ts
        for t in (ts, 1.5 * ts):
            with pytest.raises(ReferenceError, match="Ill-conditioned"):
                scalar_solution(alpha, b, c, p, t)
    with pytest.raises(ReferenceError, match="Real affine Riccati pole"):
        scalar_solution(0.5, -1.0, 2.0, 0.0, 10.0)


def _horizon_quad(a, b, c, p):
    f = lambda x: 1 / (a * x * x + b * x + c)
    return (
        quad(f, p, p + 1, epsabs=0, epsrel=1e-13)[0]
        + quad(f, p + 1, np.inf, epsabs=0, epsrel=1e-13)[0]
    )


def test_riccati_horizon_closed_form():
    rng = np.random.default_rng(11)
    for _ in range(200):
        a, b, c, p = rng.uniform(0.01, 3), *rng.normal(0, 3, size=3)
        T = riccati_horizon(a, b, c, p)
        disc = b * b - 4 * a * c
        upper = (-b + np.sqrt(max(disc, 0))) / (2 * a)
        if disc >= 0 and p <= upper:
            assert T == np.inf
        else:
            assert T == pytest.approx(_horizon_quad(a, b, c, p), rel=1e-10)
    # Double root: below it the path converges, above it the pole is 2/(2ap+b).
    assert riccati_horizon(1.0, -2.0, 1.0, 0.5) == np.inf
    assert riccati_horizon(1.0, -2.0, 1.0, 1.0) == np.inf
    assert riccati_horizon(1.0, -2.0, 1.0, 3.0) == pytest.approx(0.5)
    # Real affine pole agrees with the scalar Möbius denominator.
    alpha, b, c, p = 0.3, -1.2, 2.5, 0.4
    T = riccati_horizon(alpha, b, c, p)
    _, logy = scalar_solution(alpha, b, c, p, T * (1 - 1e-6))
    assert logy.real < -10  # y -> 0 at the pole
    with pytest.raises(ReferenceError):
        scalar_solution(alpha, b, c, p, T)


def _bulk_ode(P, c, p, t):
    _, D, K, Q = hamiltonian(P, c)
    W = P.arr("beta") - P.arr("sigma") ** 2 / 4

    def rhs(_, y):
        S = y[:4].reshape(2, 2)
        dS = Q + K.T @ S + S @ K + 2 * S @ D @ S
        return np.r_[dS.ravel(), c.j + np.trace(D @ S) + W @ np.diag(S)]

    y0 = np.r_[np.diag(p).astype(complex).ravel(), 0j]
    sol = solve_ivp(rhs, (0, t), y0, method="DOP853", rtol=1e-13, atol=1e-14)
    assert sol.success
    return sol.y[4, -1], sol.y[:4, -1].reshape(2, 2)


CRITICAL = replace(
    benchmark(),
    restricted_mode=True,
    factor1=Factor.natural(3, 0.5, 0.02, -0.55, 4),
    factor2=Factor.natural(12, 0.5, 0.02, -0.45, 15),
)


@pytest.mark.parametrize("params", [benchmark(), CRITICAL], ids=["shape", "critical"])
@pytest.mark.parametrize(
    "z, omega, p, t",
    [
        (8j, 0.5, (0, 0), 0.04),
        (0.5 + 20j, 1.0, (0.1 - 0.2j, -0.3), 1.0),
        (-1 + 5j, 0.0, (0.2j, 0.1), 3.0),
        (12.0, 0.0, (0, 0), 20.0),  # e^{tH} overflows; the old expm chart failed
    ],
)
def test_bulk_matches_dense_ode(params, z, omega, p, t):
    c = coefficients(params, Arguments(z=z, omega=omega, p=p))
    A0, S = bulk(params, c, np.array(p), t)
    A0_ref, S_ref = _bulk_ode(params, c, np.array(p), t)
    assert abs(A0 - A0_ref) <= 1e-11 * max(1, abs(A0_ref))
    np.testing.assert_allclose(S, S_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(S, S.T, atol=1e-13)


def test_bulk_recovers_affine_at_independence():
    P = replace(benchmark(), a=0.0, b=0.0, c12=0.0, c21=0.0)
    for z, t in ((8j, 0.04), (0.5 + 20j, 1.0), (-1 + 5j, 3.0)):
        A = Arguments(z=z, omega=0.5, p=(0.1 - 0.2j, -0.3))
        c = coefficients(P, A)
        C, D = affine(P, c, A.p, t)
        A0, S = bulk(P, c, np.array(A.p), t)
        assert abs(A0 - C) <= 1e-13 * max(1, abs(C))
        np.testing.assert_allclose(S, np.diag(D), atol=1e-13)


def test_bulk_raises_at_real_chart_pole():
    c = coefficients(benchmark(), Arguments(z=40.0))
    with pytest.raises(ReferenceError, match="chart singular"):
        bulk(benchmark(), c, np.zeros(2), 1.0)
