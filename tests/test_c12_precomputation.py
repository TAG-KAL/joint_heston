"""Reusing log-basis data across independent calibration parameter points."""

from dataclasses import replace

import numpy as np
import pytest

from joint_heston import Engine, LogLaguerre, benchmark
from joint_heston.pricing.realspace import EventSolver
from joint_heston.spectral import log_algebra


def test_shared_basis_and_payoff_tables_across_calibration_points():
    params = benchmark()
    settings = {"log_modes": 13, "log_scale": 7.0, "quad_nodes": 48}
    first = EventSolver(Engine(params, 3), **settings)
    second = EventSolver(Engine(replace(params, lambda_q=0.7), 3), **settings)
    assert first.generator.lam != second.generator.lam

    for name in (
        "T",
        "D1",
        "D2",
        "reflector",
        "frequencies",
        "boundary_modes",
        "boundary_vector",
        "weak_spectrum",
        "delta",
        "put_d1",
    ):
        array = getattr(first.log, name)
        assert array is getattr(second.log, name)
        assert not array.flags.writeable

    breaks = [-0.14, 0.26]
    x, w, table = first.quadrature(breaks)
    expected = np.column_stack([first.log.values(v) for v in x])
    np.testing.assert_allclose(table, expected, atol=5e-15)
    table[:] = 0
    x2, w2, other = second.quadrature(breaks)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_allclose(other, expected, atol=5e-15)
    edges = (-first.extent, breaks[0], 0.0, breaks[1], first.extent)
    assert first.log.split_quadrature(48, edges) is second.log.split_quadrature(
        48, edges
    )
    assert first.log._payoff_rule(40) is second.log._payoff_rule(40)
    assert first.log.D1 is not LogLaguerre(13, 7.1).D1


@pytest.mark.parametrize("derivatives", [False, True])
def test_real_grid_reused_across_distinct_gaussian_parameters(monkeypatch, derivatives):
    n, h = 27, 7.625
    construct = log_algebra.gaussian_sequences
    previous = construct(n, h, -0.051, 0.123, "real", derivatives=derivatives)

    def no_new_basis(*args, **kwargs):
        raise AssertionError("A warm quadrature grid rebuilt its Laguerre table")

    monkeypatch.setattr(log_algebra, "laguerre_functions", no_new_basis)

    actual = construct(n, h, -0.049, 0.1251, "real", derivatives=derivatives)
    assert not np.array_equal(actual[0], previous[0])
    reference = construct(n, h, -0.049, 0.1251, "fft", derivatives=derivatives)
    scales = (
        np.array([1.0, 0.1251, 0.1251, 0.1251**2, 0.1251**2, 0.1251**2])
        if derivatives
        else [1.0]
    )
    for real, fft in zip(actual, reference):
        assert real.shape == (2 * n, len(scales))
        np.testing.assert_allclose(real * scales, fft * scales, rtol=1e-12, atol=5e-13)


@pytest.mark.parametrize("mu,sigma", [(1e-12, 1e-11), (9e-4, 1e-3)])
def test_projected_jump_hessian_near_continuity_boundary(mu, sigma):
    from scipy.integrate import quad_vec

    from joint_heston.differentiation.direct_second import translation_second

    basis = LogLaguerre(12, 8.0)

    def integrand(z):
        y = mu + sigma * z
        first = basis.translate_derivative(y)
        # This independent construction differentiates twice in the trial
        # function and explicitly adds its distributional boundary term.
        second = translation_second(basis, y)
        return (
            np.stack(
                (
                    basis.translate(y),
                    first,
                    z * first,
                    second,
                    z * second,
                    z * z * second,
                )
            )
            * np.exp(-z * z / 2)
            / np.sqrt(2 * np.pi)
        )

    reference = quad_vec(
        integrand, -15, 15, points=[-mu / sigma], epsabs=1e-12, epsrel=1e-12
    )[0]
    for method in ("real", "fft"):
        log = LogLaguerre(12, 8.0, method)
        moments = log.gaussian_moments(mu, sigma, 48)
        np.testing.assert_allclose(moments, reference, atol=1e-10, rtol=8e-13)
        np.testing.assert_allclose(
            log.gaussian_operator(mu, sigma).matrix, moments[0], atol=5e-13, rtol=0
        )


@pytest.mark.parametrize("mu,sigma", [(0.0, 0.12), (-3.0, 0.12), (7e5, 1e6)])
def test_integrated_pricing_projection_matches_calibration_value(mu, sigma):
    for method in ("real", "fft"):
        log = LogLaguerre(18, 8.0, method)
        primal = log.gaussian_operator(mu, sigma).matrix
        moments = log.gaussian_moments(mu, sigma, 48)
        np.testing.assert_allclose(primal, moments[0], rtol=5e-13, atol=5e-13)
