"""Model invariants that must hold for the full correlated model, at any cutoff."""

from dataclasses import replace

import numpy as np
import pytest

from joint_heston import Arguments, DirectEuropean, Engine
from validation.reference import european
from validation.scenarios import get

CORRELATED = ["benchmark", "strong_cross", "high_vol_of_vol_corr"]


@pytest.mark.parametrize("name", CORRELATED)
@pytest.mark.parametrize("method", ["full", "triangular"])
def test_risk_neutral_martingale(name, method):
    s = get(name)
    P = s.params
    engine = Engine(P, 8)
    for tau in (0.04, 0.5):
        value = engine.evaluate(
            Arguments(z=1.0, omega=1), tau, s.variance, method
        ).value
        assert value == pytest.approx(np.exp((P.r - P.q) * tau), rel=1e-9)


@pytest.mark.parametrize("name", CORRELATED)
def test_characteristic_function_is_bounded(name):
    s = get(name)
    engine = Engine(s.params, 8)
    for measure in (0, 1):
        for u in (1.0, 5.0, 20.0, 60.0):
            value = engine.evaluate(
                Arguments(z=1j * u, omega=measure), 0.15, s.variance, "full"
            ).value
            assert abs(value) <= 1 + 1e-9, (measure, u, value)


@pytest.fixture(scope="module", params=["benchmark", "strong_cross"])
def put_curve(request):
    s = get(request.param)
    pricer = DirectEuropean(
        Engine(s.params, 6), log_modes=24, log_scale=6, jump_nodes=64, source_nodes=128
    )
    strikes = np.linspace(80, 120, 9)
    tau = 0.15
    puts = np.array(
        [pricer.price(s.spot, K, tau, s.variance, "put").value for K in strikes]
    )
    calls = np.array(
        [pricer.price(s.spot, K, tau, s.variance, "call").value for K in strikes]
    )
    return s, strikes, tau, puts, calls


def test_put_prices_respect_static_arbitrage_bounds(put_curve):
    s, K, tau, puts, calls = put_curve
    P = s.params
    df, dq = np.exp(-P.r * tau), np.exp(-P.q * tau)
    assert np.all(puts >= np.maximum(K * df - s.spot * dq, 0) - 1e-8)
    assert np.all(puts <= K * df + 1e-8)
    assert np.all(np.diff(puts) > 0), "puts must increase with strike"
    assert np.all(np.diff(puts) <= np.diff(K) * df + 1e-8), (
        "put slope bounded by discount"
    )
    assert np.all(np.diff(puts, 2) >= -1e-6), "butterflies must be non-negative"
    np.testing.assert_allclose(calls - puts, s.spot * dq - K * df, atol=1e-10)


def test_prices_continuous_in_correlation():
    """Shrinking the non-affine correlations moves prices to the decoupled Fourier price."""
    s = get("strong_cross")
    K, tau = 100.0, 0.15
    exact0 = european(s.decoupled, s.spot, K, tau, s.variance, "put")

    def price(eps):
        P = replace(
            s.params,
            a=eps * s.params.a,
            b=eps * s.params.b,
            c12=eps * s.params.c12,
            c21=eps * s.params.c21,
        )
        pricer = DirectEuropean(
            Engine(P, 6), log_modes=24, log_scale=6, jump_nodes=64, source_nodes=128
        )
        return pricer.price(s.spot, K, tau, s.variance, "put").value

    p0, p1, p2 = price(0.0), price(0.02), price(0.01)
    assert abs(p0 - exact0) < 5e-3  # discretisation at this cutoff (see budgets)
    d1, d2 = p1 - p0, p2 - p0
    assert d2 == pytest.approx(d1 / 2, rel=0.05, abs=1e-7), (
        "first-order response in eps"
    )
