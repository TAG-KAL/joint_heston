"""Reproducibility and data separation in the full-chart calibration benchmark."""

import numpy as np

from examples.benchmark_c13_calibration import market
from examples.benchmark_performance_v09 import PRICING
from joint_heston import Coordinates, Engine, PricingEngine


def test_simulated_joint_market_uses_all_coordinates_and_separate_validation_quotes():
    truth, model, box, data, held = market(seed=1319, days=24, n=3, m=6)
    chart = Coordinates(model, strict_boundary=True)
    x0 = chart.encode(model)
    assert x0.shape == (19,) and box.shape == (19, 2)
    assert np.all((box[:, 0] < x0) & (x0 < box[:, 1]) & (x0 != truth))
    assert len(data.quotes) == len(data.returns) == 24
    assert len(held) == 6
    assert max(data.returns) > 0 > min(data.returns)
    assert {q.contract.maturity for q in data.quotes}.isdisjoint(
        q.contract.maturity for q in held
    )
    reference = PricingEngine(
        Engine(chart.decode(truth), 3), **dict(PRICING, log_modes=6)
    )
    for q in held:
        np.testing.assert_allclose(
            q.value, reference.price(q.contract, q.S, q.v), atol=1e-12
        )
    _, repeat, _, again, _ = market(seed=1319, days=24, n=3, m=6)
    np.testing.assert_array_equal(chart.encode(repeat), x0)
    np.testing.assert_array_equal(data.returns, again.returns)
    np.testing.assert_array_equal(
        [q.value for q in data.quotes], [q.value for q in again.quotes]
    )


def test_latent_panel_omits_post_initial_variance_and_holds_out_final_quote():
    _, _, _, data, held = market(seed=1319, days=24, n=3, m=6, panel="latent")
    assert data.initial_variance == (0.028, 0.018)
    assert not data.quotes
    assert set(data.concurrent_quotes) == {0, 4, 8, 12, 16, 20}
    assert len(held) == 1 and len(data.returns) - 1 not in data.concurrent_quotes
    for q in [*held, *(marks[0] for marks in data.concurrent_quotes.values())]:
        assert q.v == (0.0, 0.0)
        assert q.error_scale == 0.8
