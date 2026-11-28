"""Independent checks of C.12 with unequal variance cutoffs in factor order."""

import numpy as np
import pytest
from scipy.linalg import expm

from joint_heston import (
    Arguments,
    DirectEuropean,
    DirectReturnFilter,
    Engine,
    JointCalibration,
    MarketData,
    Option,
    PricingEngine,
    Quote,
    benchmark,
)
from joint_heston.observations.smoothing import quote_operator
from joint_heston.spectral import stationary


def test_rectangular_generator_density_and_adjoint_kernel():
    params = benchmark()
    e = Engine(params, n=(3, 5), density_nodes=8)
    terms, assembled = e.density_projection(1)
    reference = sum(q * np.kron(b, a) for q, a, b in terms)
    np.testing.assert_allclose(assembled, reference, atol=2e-14)
    assert e.variance_shape == (3, 5) and e.variance_size == 15
    assert e.evaluate(Arguments(), 0, (0.02, 0.03)).cutoff == (3, 5)
    assert DirectEuropean(e, log_modes=4).price(
        100, 100, 0.01, (0.02, 0.03)
    ).variance_modes == (3, 5)
    with pytest.raises(ValueError, match="equal variance cutoffs"):
        _ = e.n
    stationary_coeff, _, _ = stationary(params, (3, 5))
    full = e.operators(Arguments())[1][0].dense()
    p = stationary_coeff.ravel(order="F")
    np.testing.assert_allclose(full.T @ p, 0, atol=5e-10)
    filt = DirectReturnFilter(e, log_modes=5, propagation="contour")
    dense = expm(0.02 * filt.G.dense())
    terminal = np.kron(filt.log.values(0)[:, None], np.eye(15))
    kernel = (dense @ terminal).reshape(15, 9, 15, order="F")
    np.testing.assert_allclose(filt.kernel(0.02), kernel, atol=1e-11)
    expected = np.einsum("i,ikj,k->j", p, kernel, filt.log.values(-0.01))
    np.testing.assert_allclose(
        filt.observation_action(0.01, 0.02, p), expected, atol=1e-11
    )


@pytest.mark.parametrize("bad", [(3,), (3, 0), (3, 4, 5), (False, 4), (2.5, 4)])
def test_invalid_variance_cutoffs(bad):
    with pytest.raises(ValueError):
        Engine(benchmark(), bad)


def test_rectangular_quote_projection_smoothing_and_analytic_derivatives():
    model = benchmark()
    shape = (3, 7)  # Moving likelihood quadrature uses 12 and 14 nodes.
    e = Engine(model, shape)
    a, b = e.bases
    projected, shift = quote_operator(
        e, lambda x: np.log1p(0.1 * x[:, 0] + 0.2 * x[:, 1])
    )
    reference = (
        np.eye(e.variance_size)
        + 0.1 * np.kron(np.eye(b.n), a.s * a.J)
        + 0.2 * np.kron(b.s * b.J, np.eye(a.n))
    )
    np.testing.assert_allclose(np.exp(shift) * projected, reference, atol=1e-13)
    q = Quote(Option(100, 0.1), 100, (0.028, 0.018), 3.0, 0.3)
    data = MarketData(
        returns=(0.01, -0.01),
        durations=(0.03, 0.03),
        quotes=(q,),
        concurrent_quotes={0: (q,)},
    )
    pricing = {"log_modes": 5, "log_scale": 8.0, "jump_nodes": 12, "quad_nodes": 32}
    settings = {"log_modes": 5, "log_scale": 12.0, "jump_nodes": 12}
    kernel_cal = JointCalibration(
        model, data, n=shape, pricing_settings=pricing, filter_settings=settings
    )
    cal = JointCalibration(
        model,
        data,
        n=shape,
        pricing_settings=pricing,
        filter_settings=dict(settings, observation_method="directed"),
    )
    base = cal.evaluate()
    reference = kernel_cal.evaluate()
    for name in (
        "smoothed",
        "filtered",
        "smoothed_means",
        "smoothed_covariances",
        "log_evidence",
    ):
        np.testing.assert_allclose(
            getattr(base.history, name), getattr(reference.history, name), atol=1e-12
        )
    names = ("log_shape1", "log_lambda_q")
    curv = cal.curvature(free=names, method="analytic")
    chart = cal.chart
    x = chart.encode(model)
    directions = np.eye(len(x))[[chart.names.index(name) for name in names]]
    h = 6e-4

    def evaluate(offset):
        return cal.evaluate(chart.decode(x + h * offset))

    center = evaluate(np.zeros_like(x)).loss
    for i, d in enumerate(directions):
        plus, minus = evaluate(d).loss, evaluate(-d).loss
        wide_plus, wide_minus = evaluate(2 * d).loss, evaluate(-2 * d).loss
        slope = (8 * (plus - minus) - (wide_plus - wide_minus)) / (12 * h)
        np.testing.assert_allclose(curv.gradient[i], slope, atol=1e-8)
        np.testing.assert_allclose(
            curv.matrix[i, i], (plus + minus - 2 * center) / h**2, atol=4e-6
        )
    u, v = directions
    mixed = (
        evaluate(u + v).loss
        - evaluate(u - v).loss
        - evaluate(v - u).loss
        + evaluate(-u - v).loss
    ) / (4 * h * h)
    np.testing.assert_allclose(curv.matrix[0, 1], mixed, atol=2e-6)


def test_rectangular_resolution_ladders_refine_each_factor():
    model = benchmark()
    v = (0.028, 0.018)
    option = Option(100, 0.0)
    settings = {"log_modes": 4, "jump_nodes": 12, "quad_nodes": 32}
    pricer = PricingEngine(Engine(model, (3, 6)), **settings)
    report = pricer.price_checked(option, 100, v)
    assert [r["n"] for r in report.history if r["axis"] == "spectral"] == [
        (3, 6),
        (4, 8),
        (5, 10),
    ]
    assert [
        r["n"] for r in report.history if r["axis"].startswith("variance_modes")
    ] == [(6, 10), (5, 13)]
    cal = JointCalibration(
        model,
        MarketData(quotes=(Quote(option, 100, v, 0.0, 0.1),)),
        n=(3, 6),
        pricing_settings=settings,
    )
    checks = cal.verify()
    assert checks.status == "REFINEMENT_TOLERANCE_MET"
    assert [row["configuration"]["n"] for row in checks.rows] == [
        (3, 6),
        (4, 7),
        (5, 8),
        (6, 8),
        (5, 9),
        (5, 8),
    ]
