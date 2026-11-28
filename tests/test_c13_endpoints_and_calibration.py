"""Independent finite checks for C.13 Möbius completion and directional curvature."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.calibration.european_quote_fit import PRICING, synthetic_quotes
from benchmarks.workloads import joint
from joint_heston import Engine, JointCalibration, LogLaguerre, MarketData, benchmark
from joint_heston.analytical import endpoint_boundary_correction, endpoint_kernel
from joint_heston.analytical.mobius import endpoint_action, endpoint_factors
from joint_heston.pricing.realspace import RealGenerator
from joint_heston.spectral.canonical_bands import CanonicalBands


@pytest.mark.parametrize("z,t", [(0, 0.04), (8j, 0.5), (20j, 0.04), (80j, 0.5)])
def test_endpoint_coefficient_recurrence_and_orientation(z, t):
    f = benchmark().factor1
    n = 128
    b, c = f.eta * z - f.kappa_q, z * (z - 1) / 2
    left, diagonal, right, scalar = endpoint_factors(f, b, c, t, n)
    reference = scalar * (right * diagonal) @ left.T
    kernel = endpoint_kernel(f, b, c, t, n)
    np.testing.assert_allclose(kernel, reference, rtol=5e-13, atol=3e-14)
    np.testing.assert_allclose(
        kernel[:12, :7], endpoint_kernel(f, b, c, t, 7, start_modes=12)
    )
    x = np.random.default_rng(40).standard_normal(n)
    np.testing.assert_allclose(
        kernel @ x, endpoint_action(f, b, c, t, x), atol=3e-14, rtol=3e-13
    )


def test_boundary_integral_independently_completes_the_finite_generator():
    f, n, z, t = benchmark().factor1, 7, 8j, 0.17
    b, c = f.eta * z - f.kappa_q, z * (z - 1) / 2
    G = CanonicalBands.from_factor(f, b, c, n).dense()
    K = endpoint_kernel(f, b, c, t, n)
    correction = endpoint_boundary_correction(f, b, c, t, n)
    assert np.linalg.norm(correction) > 1e-5
    np.testing.assert_allclose(K - correction, expm(t * G), atol=3e-13, rtol=2e-12)
    # With physical zero tilt the independent diagonal CIR generator has no leakage.
    np.testing.assert_array_equal(
        endpoint_boundary_correction(f, -f.kappa_p, 0, 0.17, 1), [[0]]
    )
    model = RealGenerator(Engine(benchmark(), (3, 5)), LogLaguerre(4), "Q").canonical
    terminal = np.random.default_rng(5).normal(size=(3, 5, 2))
    actual = model.endpoint_completion(z, t, terminal, boundary_integral=True)
    ordinary = model.endpoint_completion(z, t, terminal)
    for x, y in zip(actual, ordinary):
        np.testing.assert_allclose(x, y, atol=5e-13, rtol=3e-12)


def test_joint_hessian_vector_reuses_common_kernel_columns(monkeypatch):
    cal = joint()
    names = ("log_sigma_j", "log_kappa_q1", "log_lambda_p")
    v = np.array([0.3, -0.7, 1.1])
    expected = cal.curvature(free=names, method="analytic").matrix @ v
    x = cal.chart.encode(cal.model)
    dx = np.zeros_like(x)
    dx[[cal.chart.names.index(k) for k in names]] = v
    h = 1e-4
    gradients = [
        cal.analytic_jacobian(cal.chart.decode(x + step * dx), free=names)[2]
        for step in (-h, h)
    ]
    np.testing.assert_allclose(
        (gradients[1] - gradients[0]) / (2 * h), expected, rtol=2e-6, atol=3e-8
    )

    cal.filter_settings = dict(cal.filter_settings, propagation="contour")
    calls = []
    ordinary = RealGenerator.contour_components

    def tracked(g, initial, time, **kw):
        if g.measure == "P":
            calls.append((len(initial), time))
        return ordinary(g, initial, time, **kw)

    monkeypatch.setattr(RealGenerator, "contour_components", tracked)
    np.testing.assert_allclose(
        cal.hessian_vector(v, free=names), expected, atol=1e-9, rtol=3e-10
    )
    shared = [time for count, time in calls if count > 1]
    assert shared == list(dict.fromkeys(cal.data.durations))
    assert (2 + 2 * len(v), shared[0]) in calls
    with pytest.raises(ValueError):
        cal.hessian_vector([0, 1], free=names)


@pytest.mark.parametrize("method,budget", [("kernel", 5000), ("directed", 1215)])
def test_restricted_directional_curvature_with_a_small_storage_budget(method, budget):
    base = joint()
    cal = JointCalibration(
        base.model.restricted(),
        base.data,
        n=base.n,
        pricing_settings=base.pricing_settings,
        filter_settings=base.filter_settings,
    )
    names = ("log_lambda_q_gap", "log_sigma_j")
    vector = np.array([0.3, -0.1])
    expected = cal.curvature(free=names, method="analytic").matrix @ vector
    cal.filter_settings = dict(
        cal.filter_settings,
        propagation="contour",
        observation_method=method,
        max_entries=budget,
    )
    np.testing.assert_allclose(
        cal.hessian_vector(vector, free=names), expected, rtol=1e-10, atol=1e-10
    )


def test_trust_region_fits_with_hessian_vector_products(monkeypatch):
    p = benchmark()
    start = replace(p, factor1=replace(p.factor1, kappa_q=3.3), lambda_q=0.65)
    cal = JointCalibration(
        start, MarketData(quotes=synthetic_quotes()), n=3, pricing_settings=PRICING
    )

    def full_hessian(*args, **kwargs):
        pytest.fail("Optimizer assembled a full Hessian")

    monkeypatch.setattr(cal, "curvature", full_hessian)
    result = cal.fit(
        ("log_kappa_q1", "log_lambda_q"),
        optimizer="trust-hvp",
        gradient="analytic",
        information=False,
    )
    assert result.success and result.optimizer.nhev > 0
    np.testing.assert_allclose(
        [result.parameters.factor1.kappa_q, result.parameters.lambda_q],
        [4, 0.8],
        rtol=2e-7,
    )
