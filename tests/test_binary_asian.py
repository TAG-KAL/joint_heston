"""Settlement, valuation and hedging of a binary on the final minute's average."""

from dataclasses import replace

import numpy as np
import pytest

from joint_heston import (
    BinaryAsian,
    Engine,
    Holding,
    LinearPerpetual,
    Portfolio,
    PricingEngine,
    benchmark,
    simulate_states,
)

SECONDS_PER_YEAR = 365 * 24 * 60 * 60
FIXING_SECONDS = np.arange(841, 901)
INITIAL_VARIANCE = (0.028, 0.018)


def test_schedule_and_merged_simulation_times():
    contract = BinaryAsian(100)
    np.testing.assert_allclose(
        np.asarray(contract.monitoring) * SECONDS_PER_YEAR,
        FIXING_SECONDS,
        rtol=0,
        atol=2e-13,
    )
    assert contract.maturity == pytest.approx(900 / SECONDS_PER_YEAR)

    # This mesh already includes multiple fixing seconds, including expiry.
    times = np.asarray(contract.simulation_times(90))
    expected_seconds = np.union1d(np.arange(0, 901, 10), FIXING_SECONDS)
    assert np.all(np.diff(times) > 0)
    np.testing.assert_allclose(
        times * SECONDS_PER_YEAR, expected_seconds, rtol=0, atol=3e-13
    )


def test_payoff_uses_only_fixings_and_pays_strictly_above_strike():
    contract = BinaryAsian(100, cash=2.5)
    seconds = np.union1d([0, 840, 840.5, 854.5, 899.5], FIXING_SECONDS)
    times = seconds / SECONDS_PER_YEAR
    indices = np.searchsorted(seconds, FIXING_SECONDS)
    spot = np.full((2, 2, len(times)), 1_000.0)
    # Include crossings in both directions between the average and the last fixing.
    spot[0, 0, indices] = 99
    spot[0, 0, -1] = 158  # sum 5999, high terminal spot
    spot[0, 1, indices] = 99
    spot[0, 1, -1] = 160  # sum 6001
    spot[1, 0, indices] = 101
    spot[1, 0, -1] = 41  # sum 6000, tie
    spot[1, 1, indices] = 101
    spot[1, 1, -1] = 42  # sum 6001, low terminal spot
    np.testing.assert_array_equal(contract.payoff(spot, times), [[0, 2.5], [0, 2.5]])
    assert contract.payoff(spot[1, 0], times) == 0

    # A nearby observation cannot take the place of the missing whole-second fixing.
    times[indices[25]] -= 0.1 / SECONDS_PER_YEAR
    with pytest.raises(ValueError):
        contract.payoff(spot, times)


def test_price_matches_discounted_cash_hits_from_independent_q_paths():
    model = replace(benchmark(), m=1.25)
    pricer = PricingEngine(Engine(model, 3))
    contract = BinaryAsian(100, cash=1.75)
    maturity = 900 / SECONDS_PER_YEAR
    steps, count, seed = 7, 256, 317
    # Form the time grid and the cash payoff directly from the contract convention.
    times = np.union1d(
        np.linspace(0, maturity, steps + 1), FIXING_SECONDS / SECONDS_PER_YEAR
    )
    paths = simulate_states(
        model,
        100,
        INITIAL_VARIANCE,
        maturity,
        paths=count,
        steps=steps,
        measure="Q",
        seed=seed,
        times=times,
    )
    indices = np.searchsorted(times, FIXING_SECONDS / SECONDS_PER_YEAR)
    hits = np.count_nonzero(paths.spot[:, indices].mean(axis=1) > 100)
    assert 0 < hits < count
    expected = np.exp(-model.r * maturity) * contract.cash * hits / count
    actual = pricer.price(
        contract,
        100,
        INITIAL_VARIANCE,
        allow_simulation=True,
        paths=count,
        steps=steps,
        seed=seed,
    )
    assert actual == pytest.approx(expected, abs=2e-14, rel=0)


def test_short_binary_perpetual_hedge_reduces_holdout_variance():
    model = benchmark()
    pricer = PricingEngine(Engine(model, 3))
    binary = BinaryAsian(100)
    perp = LinearPerpetual(multiplier=2.0)
    portfolio = Portfolio([Holding(binary, -1), Holding(perp)])

    def scenarios(seed):
        return portfolio.scenarios(
            pricer,
            100,
            INITIAL_VARIANCE,
            binary.maturity,
            paths=384,
            steps=7,
            measure="P",
            seed=seed,
        )

    training = scenarios(230)
    hedge = portfolio.minimum_variance_hedge(training, hedge_index=1)
    assert hedge > 0
    # For a fixed short binary the sample minimum-variance position has this closed form.
    assert hedge == pytest.approx(training.covariance[0, 1] / training.covariance[1, 1])

    holdout = scenarios(811)
    seconds = np.rint(holdout.paths.times * SECONDS_PER_YEAR).astype(int)
    indices = np.searchsorted(seconds, FIXING_SECONDS)
    np.testing.assert_array_equal(seconds[indices], FIXING_SECONDS)
    spot = holdout.paths.spot
    settlement = (spot[:, indices].mean(axis=1) > 100).astype(float)
    expected_binary_gain = settlement - holdout.marks[0] * np.exp(
        model.r * binary.maturity
    )
    np.testing.assert_allclose(
        holdout.gains[:, 0], expected_binary_gain, atol=1e-13, rtol=0
    )

    dt = np.diff(holdout.paths.times)
    funding = (model.r - model.q) * spot[:, :-1] * dt
    reinvest = np.exp(model.r * (binary.maturity - holdout.paths.times[1:]))
    expected_perp_gain = perp.multiplier * (
        (np.diff(spot, axis=1) - funding) * reinvest
    ).sum(axis=1)
    np.testing.assert_allclose(
        holdout.gains[:, 1], expected_perp_gain, atol=1e-12, rtol=0
    )
    hedged = holdout.gains @ [-1, hedge]
    assert np.var(hedged, ddof=1) < np.var(expected_binary_gain, ddof=1)
