"""Optimizer entry point for the C.14 directional adjoint."""

from dataclasses import replace

import numpy as np

from joint_heston import (
    Engine,
    JointCalibration,
    MarketData,
    Option,
    PricingEngine,
    Quote,
    benchmark,
)


def test_adjoint_trust_fit_recovers_one_simulated_coordinate(monkeypatch):
    p = benchmark()
    settings = {"log_modes": 5, "log_scale": 8.0, "jump_nodes": 16, "quad_nodes": 40}
    option = Option(100, 0.1, "put")
    v = (0.028, 0.018)
    price = PricingEngine(Engine(p, 3), **settings).price(option, 100, v)
    quote = Quote(option, 100, v, price, 0.1)
    cal = JointCalibration(
        replace(p, lambda_q=p.lambda_q * 0.95),
        MarketData(quotes=(quote,)),
        n=3,
        pricing_settings=settings,
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("Requested directional trust fit assembled a full Hessian")

    monkeypatch.setattr(cal, "curvature", unexpected)
    result = cal.fit(
        ("log_lambda_q",),
        gradient="contour-adjoint",
        optimizer="trust-hvp",
        maxiter=12,
        information=False,
    )
    assert result.success and result.optimizer.nhev > 0
    assert result.diagnostics["contour_adjoint"]["method"] == "contour_adjoint"
    np.testing.assert_allclose(result.parameters.lambda_q, p.lambda_q, rtol=2e-7)
