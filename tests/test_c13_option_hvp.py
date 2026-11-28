"""Hessian-vector surfaces with shared generators, boundary sources and strikes."""

import numpy as np
import pytest

from examples.benchmark_performance_v09 import FILTER, PRICING, V, joint
from joint_heston import JointCalibration, MarketData, Option, Quote, benchmark
from joint_heston.pricing.realspace import RealGenerator


@pytest.mark.parametrize("decline_batch", [False, True])
def test_mixed_surface_and_concurrent_quotes_share_contour_hierarchy(
    monkeypatch, decline_batch
):
    def quote(k, t, kind, payoff="vanilla", cash=1):
        return Quote(Option(k, t, kind, payoff, cash), 100, V, 2.0, 2.0)

    put = quote(100, 0.08, "put")
    digital = quote(95, 0.08, "call", "cash_digital", 2.5)
    quotes = (
        put,
        quote(108, 0.08, "put"),
        quote(102, 0.08, "call"),
        quote(97, 0.08, "put", "asset_digital"),
        quote(110, 0.12, "put"),
        quote(105, 0, "put"),
    )
    data = MarketData(
        returns=(0.01,),
        durations=(0.03,),
        quotes=quotes,
        concurrent_quotes={0: (put, digital)},
        quote_covariances={0: [[4.0, 0.1], [0.1, 4.0]]},
    )
    cal = JointCalibration(
        benchmark(), data, n=3, pricing_settings=PRICING, filter_settings=FILTER
    )
    names = ("log_shape1", "log_sigma_j", "log_lambda_q")
    direction = np.array([0.25, -0.12, 0.7])
    reference = cal.curvature(free=names, method="analytic").matrix @ direction
    cal.pricing_settings = dict(PRICING, propagation="contour")
    ordinary = RealGenerator.contour_components
    calls = []

    def tracked(g, initial, time, **kw):
        if g.measure == "Q" and len(initial) > 1:
            calls.append((g.stock, time, len(initial), initial.shape[-1]))
            if decline_batch and len(initial) > 4:
                return None
        return ordinary(g, initial, time, **kw)

    monkeypatch.setattr(RealGenerator, "contour_components", tracked)
    actual = cal.hessian_vector(direction, free=names)
    np.testing.assert_allclose(actual, reference, rtol=3e-9, atol=2e-10)
    components = 2 + 2 * len(names)
    assert sorted(c for c in calls if c[2] == components) == [
        (False, 0.08, components, 2),
        (False, 0.12, components, 1),
        # Parity prices the vanilla call from the cash put field; only the
        # asset digital stays on the share numeraire.
        (True, 0.08, components, 1),
    ]
    assert any(c[2] == 4 for c in calls) == decline_batch


@pytest.mark.parametrize("method", ["kernel", "auto"])
def test_joint_jacobian_batches_return_and_option_first_derivatives(
    monkeypatch, method
):
    cal = joint()
    names = ("log_shape1", "log_kappa_q1", "log_sigma_j", "log_lambda_p")
    expected = cal.analytic_jacobian(free=names)
    cal.pricing_settings = dict(PRICING, propagation="contour")
    cal.filter_settings = dict(FILTER, propagation="contour", observation_method=method)
    calls = []
    ordinary = RealGenerator.contour_components

    def tracked(g, initial, time, **kw):
        if len(initial) > 1:
            calls.append((g.measure, time, len(initial)))
        return ordinary(g, initial, time, **kw)

    monkeypatch.setattr(RealGenerator, "contour_components", tracked)
    actual = cal.analytic_jacobian(free=names)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=5e-10, atol=1e-10)
    assert sorted(calls) == [("P", 0.03, 1 + len(names)), ("Q", 0.1, 1 + len(names))]


def test_joint_observed_hessian_shares_each_triangular_row(monkeypatch):
    cal = joint()
    names = ("log_shape1", "log_sigma_j", "log_lambda_q")
    expected = cal.curvature(free=names, method="analytic")
    cal.pricing_settings = dict(PRICING, propagation="contour")
    cal.filter_settings = dict(FILTER, propagation="contour")
    calls = []
    ordinary = RealGenerator.contour_components

    def tracked(g, initial, time, **kw):
        if len(initial) > 1:
            calls.append((g.measure, len(initial)))
        return ordinary(g, initial, time, **kw)

    monkeypatch.setattr(RealGenerator, "contour_components", tracked)
    actual = cal.curvature(free=names, method="analytic")
    np.testing.assert_allclose(actual.matrix, expected.matrix, rtol=3e-10, atol=2e-10)
    np.testing.assert_allclose(
        actual.gradient, expected.gradient, rtol=3e-10, atol=2e-10
    )
    assert sorted(calls) == [(measure, k) for measure in ("P", "Q") for k in (4, 6, 8)]


def test_automatic_option_jacobian_counts_live_parameter_directions(monkeypatch):
    q = Quote(Option(100, 0.04, "put"), 100, V, 1.7, 0.4)
    settings = dict(PRICING, log_modes=24)
    cal = JointCalibration(
        benchmark(), MarketData(quotes=(q,)), n=3, pricing_settings=settings
    )
    names = ("log_kappa_q1", "log_lambda_q", "log_lambda_p")
    expected = cal.analytic_jacobian(free=names)
    cal.pricing_settings = dict(settings, propagation="auto")
    selected = []
    ordinary = RealGenerator.contour_components

    def tracked(g, initial, time, **kw):
        if "shared_directions" in kw:
            selected.append(
                (
                    initial.shape[-1],
                    kw["shared_directions"],
                    g.use_contour(kw["shared_directions"]),
                )
            )
        return ordinary(g, initial, time, **kw)

    monkeypatch.setattr(RealGenerator, "contour_components", tracked)
    actual = cal.analytic_jacobian(free=names)
    assert selected == [(1, 2, True)]  # lambda_P is inactive under Q.
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=5e-10, atol=1e-10)
