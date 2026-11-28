"""The references must be trustworthy before anything is judged against them."""

import numpy as np
import pytest

from validation.reference import (
    black_scholes,
    closed_form_transform,
    european,
    ode_transform,
    simulate_european,
)
from validation.reference.fourier import black_scholes_lewis
from validation.scenarios import scenarios

DECOUPLED = [s for s in scenarios().values() if s.is_decoupled]


@pytest.mark.parametrize("K", [60.0, 90.0, 100.0, 110.0, 160.0])
@pytest.mark.parametrize("tau", [0.01, 0.5, 3.0])
def test_lewis_integral_reproduces_black_scholes(K, tau):
    for kind in ("call", "put"):
        exact = black_scholes(100.0, K, tau, 0.25, 0.04, 0.01, kind)
        assert black_scholes_lewis(
            100.0, K, tau, 0.25, 0.04, 0.01, kind
        ) == pytest.approx(exact, abs=1e-10)


@pytest.mark.parametrize("s", DECOUPLED, ids=lambda s: s.name)
@pytest.mark.parametrize("z", [8j, -3 + 20j, 0.5 + 4j, 1.0, 60j])
@pytest.mark.parametrize("measure", ["Q", "P"])
def test_closed_form_matches_riccati_ode(s, z, measure):
    for tau in (0.01, 0.5, 2.0):
        a = closed_form_transform(s.params, z, tau, s.variance, measure)
        b = ode_transform(s.params, z, tau, s.variance, measure=measure)
        assert abs(a - b) <= 1e-11 * max(1.0, abs(b))


@pytest.mark.parametrize("s", DECOUPLED, ids=lambda s: s.name)
def test_reference_martingale_and_normalisation(s):
    P = s.params
    for tau in (0.04, 1.0):
        assert closed_form_transform(P, 0.0, tau, s.variance) == pytest.approx(
            1.0, abs=1e-15
        )
        assert closed_form_transform(P, 1.0, tau, s.variance) == pytest.approx(
            np.exp((P.r - P.q) * tau), rel=1e-13
        )


@pytest.mark.parametrize("s", DECOUPLED, ids=lambda s: s.name)
def test_reference_prices_are_arbitrage_free(s):
    strikes = np.linspace(70, 130, 13)
    puts = np.array(
        [european(s.params, 100, K, 0.15, s.variance, "put") for K in strikes]
    )
    assert np.all(np.diff(puts) > 0)
    assert np.all(np.diff(puts, 2) > -1e-10)
    P = s.params
    lower = np.maximum(strikes * np.exp(-P.r * 0.15) - 100 * np.exp(-P.q * 0.15), 0)
    assert np.all(puts >= lower - 1e-10)


def test_monte_carlo_raw_estimate_agrees_with_fourier():
    """Validates the simulator itself, using the uncontrolled estimator."""
    s = scenarios()["big_jumps"]
    strikes = (90.0, 100.0, 110.0)
    r = simulate_european(
        s.params, s.spot, strikes, 0.15, s.variance, paths=60_000, steps=60
    )
    exact = np.array(
        [european(s.params, s.spot, K, 0.15, s.variance, "put") for K in strikes]
    )
    assert np.all(np.abs(r.raw_price - exact) <= 4 * r.raw_stderr + 2 * r.bias + 1e-3)
