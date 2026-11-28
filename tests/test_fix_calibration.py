"""Calibration and jet fixes: parity-aware calls, analytic chart directions,
exact default gradients and shared trust-region curvature."""

from dataclasses import replace

import numpy as np

from examples.benchmark_performance_v09 import FILTER, FREE, PRICING, V, joint
from joint_heston import JointCalibration, MarketData, Option, Quote, benchmark
from joint_heston.differentiation.coordinates import chart_jet
from joint_heston.differentiation.realspace import direct_sensitivity
from joint_heston.differentiation.structural import natural_vector
from joint_heston.engine import Engine
from joint_heston.pricing.unified import PricingEngine


def _parity_pair():
    """Two joint calibrations whose only difference is a call vs its parity put."""
    model = benchmark()
    call = Option(102, 0.1)
    put = replace(call, kind="put")
    options = PricingEngine(Engine(model, 3), **PRICING).options
    offset = options.parity_offset(call, 100)

    def data(contract, value):
        quote = Quote(contract, 100, V, value, 0.3)
        return MarketData(
            returns=(0.01, -0.01),
            durations=(0.03, 0.03),
            quotes=(quote,),
            concurrent_quotes={0: (quote,)},
        )

    target = 3.0
    calls = JointCalibration(
        model, data(call, target), n=3, pricing_settings=PRICING, filter_settings=FILTER
    )
    puts = JointCalibration(
        model,
        data(put, target - offset),
        n=3,
        pricing_settings=PRICING,
        filter_settings=FILTER,
    )
    return options, call, put, offset, calls, puts


def test_call_price_gradient_and_hvp_satisfy_parity_through_calibration():
    options, call, put, offset, calls, puts = _parity_pair()
    assert options.call_parity
    c, p = options.price(call, 100, V), options.price(put, 100, V)
    assert abs(c - p - offset) <= 1e-12 * max(1.0, abs(c))
    rng = np.random.default_rng(3)
    d = rng.normal(size=19)
    d[17] = 0.0
    dc = direct_sensitivity(options, call, 100, V, d)
    dp = direct_sensitivity(options, put, 100, V, d)
    assert abs(dc.value - dp.value - offset) <= 1e-12 * max(1.0, abs(dc.value))
    assert abs(dc.derivative - dp.derivative) <= 1e-12 * max(1.0, abs(dp.derivative))
    # The call and parity-shifted put objectives are the same finite objective.
    a, b = calls.evaluate(), puts.evaluate()
    assert abs(a.loss - b.loss) <= 1e-12 * max(1.0, abs(a.loss))
    ga = calls.analytic_jacobian(free=FREE)
    gb = puts.analytic_jacobian(free=FREE)
    for x, y in zip(ga, gb):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
    direction = np.array([0.3, -0.2, 0.5, 0.1])
    ha = calls.hessian_vector(direction, free=FREE)
    hb = puts.hessian_vector(direction, free=FREE)
    np.testing.assert_allclose(ha, hb, rtol=1e-12, atol=1e-12)
    ca = calls.contour_adjoint_gradient(free=FREE)
    cb = puts.contour_adjoint_gradient(free=FREE)
    np.testing.assert_allclose(ca, cb, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ca, ga[2], rtol=1e-8, atol=1e-10)


def test_chart_directions_are_the_analytic_chart_jet():
    cal = joint()
    chart = cal.chart
    x = chart.encode(cal.model)
    rng = np.random.default_rng(0)
    e = rng.normal(size=len(x))
    for j in range(len(x)):
        d = np.eye(len(x))[j]
        analytic = cal._chart_direction(x, j, 1e-4)
        np.testing.assert_array_equal(analytic, chart.direction(x, d))
        est = []
        for h in (1e-3, 5e-4):
            est.append(
                (
                    natural_vector(chart.decode(x + h * d))
                    - natural_vector(chart.decode(x - h * d))
                )
                / (2 * h)
            )
        np.testing.assert_allclose(analytic, (4 * est[1] - est[0]) / 3, atol=1e-9)
        # Mixed second derivative of the same jet against differenced tangents.
        mixed = chart_jet(chart, x, d, e).a[3]
        h = 1e-4
        fd = (chart.direction(x + h * e, d) - chart.direction(x - h * e, d)) / (2 * h)
        np.testing.assert_allclose(mixed, fd, atol=1e-6)


def test_default_hybrid_gradient_is_the_exact_score():
    cal = joint()
    assert cal._hybrid_uses_exact_jets()
    res = cal.fit(FREE, maxiter=1, information=True)
    x = cal.chart.encode(res.parameters)
    exact = cal.analytic_jacobian(res.parameters, x, FREE)
    np.testing.assert_allclose(res.gradient, exact[2], rtol=1e-12, atol=1e-14)
    assert "analytic finite joint jets" in res.diagnostics["gradient_method"]
    # The labelled finite-difference hybrid is O(step^2) away from it.
    hybrid = cal.local_jacobian(res.parameters, x, FREE)[2]
    assert 1e-10 < np.abs(hybrid - exact[2]).max() < 1e-5


def test_trust_reuses_one_curvature_per_iterate(monkeypatch):
    from scipy.optimize import minimize

    import joint_heston.workflow.joint_curvature as jc

    cal = joint()
    built = {"jacobian": 0, "curvature": 0}
    jac, curv = jc.analytic_joint_jacobian, jc.analytic_joint_curvature

    def count(name, f):
        def wrapped(*args, **kwargs):
            built[name] += 1
            return f(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(jc, "analytic_joint_jacobian", count("jacobian", jac))
    monkeypatch.setattr(jc, "analytic_joint_curvature", count("curvature", curv))
    res = cal.fit(FREE, gradient="analytic", optimizer="trust", maxiter=3)
    # One up-front validation Jacobian plus the final information matrix.
    assert built["jacobian"] <= 2
    assert 1 <= built["curvature"] <= res.optimizer.nit
    # Same iterates as rebuilding the gradient and Hessian independently.
    monkeypatch.setattr(jc, "analytic_joint_jacobian", jac)
    monkeypatch.setattr(jc, "analytic_joint_curvature", curv)
    idx = [cal.chart.names.index(k) for k in FREE]
    x0 = cal.chart.encode(cal.model)

    def decode(y):
        x = x0.copy()
        x[idx] = y
        return cal.chart.decode(x), x

    reference = minimize(
        lambda y: cal.evaluate(decode(y)[0]).loss,
        x0[idx],
        method="trust-constr",
        jac=lambda y: cal.analytic_jacobian(*decode(y), FREE)[2],
        hess=lambda y: cal.curvature(decode(y)[0], FREE, method="analytic").matrix,
        options={"maxiter": 3, "gtol": 1e-7},
    )
    np.testing.assert_allclose(res.coordinates, reference.x, rtol=1e-10, atol=1e-12)


def test_contour_adjoint_fallback_reuses_the_base_evaluation(monkeypatch):
    import joint_heston.workflow.contour_adjoint as ca

    cal = joint()
    base = cal.evaluate()
    monkeypatch.setattr(ca, "_ineligible", lambda *args: "forced fallback")
    calls = []
    original = type(cal).evaluate
    monkeypatch.setattr(
        type(cal), "evaluate", lambda self, P=None: calls.append(1) or original(self, P)
    )
    op = ca.contour_adjoint_operator(cal, cal.model, FREE, base=base)
    gradient = op()
    hvp = op(np.array([0.3, -0.2, 0.5, 0.1]))
    assert cal.last_contour_adjoint["method"] == "directional_fallback"
    assert not calls
    monkeypatch.setattr(type(cal), "evaluate", original)
    np.testing.assert_allclose(
        gradient, cal.analytic_jacobian(free=FREE)[2], rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        hvp,
        cal.hessian_vector(np.array([0.3, -0.2, 0.5, 0.1]), free=FREE),
        rtol=1e-12,
        atol=1e-14,
    )
