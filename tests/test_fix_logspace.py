"""Regression tests for the log-price pricing layer fixes."""

import time

import numpy as np
import pytest

from joint_heston import DirectEuropean, Engine, benchmark
from joint_heston.contracts.options import Option
from joint_heston.direct import LogLaguerre
from joint_heston.pricing.options import OptionPricer
from joint_heston.pricing.realspace import EventSolver, RealGenerator
from joint_heston.pricing.unified import PricingEngine
from joint_heston.spectral import gaussian_banded as gb
from joint_heston.spectral import log_algebra

V = (0.028, 0.018)


@pytest.fixture(scope="module")
def engine():
    return Engine(benchmark(), 5)


def test_default_jump_method_is_real_quadrature(engine):
    assert LogLaguerre(6, 6.0).jump_method == "real"
    assert DirectEuropean(engine, log_modes=6).log.jump_method == "real"
    assert EventSolver(engine, log_modes=6).log.jump_method == "real"


@pytest.mark.parametrize(
    "measure,stock,weight", [("Q", False, 1.0), ("Q", True, 1.0), ("P", False, 1.0)]
)
def test_raw_action_matches_native_tensor(engine, measure, stock, weight):
    log = LogLaguerre(14, 6.0)
    g = RealGenerator(engine, log, measure=measure, stock=stock, return_weight=weight)
    x = np.random.default_rng(3).standard_normal((g.size, 3))
    for adjoint in (False, True):
        expected = g.G.batch_action(x, adjoint)
        actual = g.raw_action(x, adjoint)
        assert np.abs(actual - expected).max() <= 1e-13 * np.abs(expected).max()
    np.testing.assert_allclose(
        g.raw_action(x[:, 0]), g.G.batch_action(x[:, :1])[:, 0], rtol=0, atol=1e-11
    )


def test_direct_maturities_chain_from_cached_states(engine):
    taus = (0.05, 0.15, 0.4)
    chained = DirectEuropean(engine, log_modes=10)
    for tau in taus:
        chained.propagate(tau)
    for tau in taus:
        fresh = DirectEuropean(engine, log_modes=10).propagate(tau)
        np.testing.assert_allclose(chained.propagate(tau), fresh, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("propagation", "tolerance"),
    # One fixed method: chaining is exact to roundoff. "auto" may use Taylor
    # on a short chained segment and the contour on the full maturity, which
    # agree to the contour's certified relative tolerance (1e-10).
    [("taylor", 1e-12), ("auto", 1e-10)],
)
def test_option_surface_chains_maturities(engine, propagation, tolerance):
    contracts = [Option(K, T, "put") for T in (0.4, 0.1, 0.25) for K in (90, 100)]
    pricer = OptionPricer(engine, log_modes=10, propagation=propagation)
    surface = pricer.surface(contracts, 100.0, V)
    for o, value in zip(contracts, surface):
        fresh = OptionPricer(engine, log_modes=10, propagation=propagation).price(
            o, 100.0, V
        )
        assert abs(value - fresh) < tolerance * max(1.0, abs(fresh))


def test_call_parity_option(engine):
    pricer = OptionPricer(engine, log_modes=10, call_parity=True)
    P = engine.params
    T = 0.2
    for K in (85.0, 100.0, 120.0):
        c = pricer.price(Option(K, T, "call"), 100.0, V)
        p = pricer.price(Option(K, T, "put"), 100.0, V)
        forward = 100.0 * np.exp(-P.q * T) - K * np.exp(-P.r * T)
        assert abs(c - p - forward) < 1e-12
    # Both kinds share one cash-numeraire propagation per maturity.
    assert False not in pricer._solvers or True not in pricer._solvers
    assert True not in pricer._solvers
    # Bermudan calls keep the stock numeraire.
    pricer.price(Option(100.0, T, "call", exercise=(0.1,)), 100.0, V)
    assert True in pricer._solvers


def test_parity_greeks_and_second_order_follow_the_put(engine):
    pricer = PricingEngine(engine, log_modes=10, call_parity=True)
    T, S = 0.2, 100.0
    call, put = Option(95.0, T, "call"), Option(95.0, T, "put")
    gc = pricer.greeks(call, S, V, method="analytic")
    gp = pricer.greeks(put, S, V, method="analytic")
    assert abs(gc["value"] - pricer.price(call, S, V)) < 1e-12
    assert abs(gc["delta"] - gp["delta"] - np.exp(-engine.params.q * T)) < 1e-12
    assert gc["gamma"] == gp["gamma"]
    h = 1e-3
    fd = (pricer.price(call, S + h, V) - pricer.price(call, S - h, V)) / (2 * h)
    assert abs(gc["delta"] - fd) < 1e-5
    d = np.zeros(19)
    d[17] = 1.0
    rc = pricer.structural_second(call, S, V, d)
    rp = pricer.structural_second(put, S, V, d)
    assert abs(rc.value - pricer.price(call, S, V)) < 1e-10
    assert rc.mixed == rp.mixed


def test_value_sequences_reuse_cached_scores(monkeypatch):
    args = (11, 7.25, -0.0731, 0.1377, "real")
    scores = log_algebra.gaussian_sequences(*args)

    def forbidden(*a, **k):
        raise AssertionError("value-only call integrated the law again")

    monkeypatch.setattr(log_algebra, "_gaussian_sequences", forbidden)
    values = log_algebra.gaussian_sequences(*args, derivatives=False)
    for v, s in zip(values, scores):
        assert v.shape == (22, 1) and not v.flags.writeable
        np.testing.assert_array_equal(v[:, 0], s[:, 0])


def test_gaussian_moment_cache_ignores_nodes_and_first_order_is_cheap():
    log = LogLaguerre(8, 6.0)
    first = log.gaussian_moments(-0.05, 0.12, 48, order=1)
    assert len(first) == 3
    full = log.gaussian_moments(-0.05, 0.12, 64)
    assert len(full) == 6
    np.testing.assert_allclose(full[:3], first, rtol=0, atol=1e-14)
    assert log.gaussian_moments(-0.05, 0.12, 16) is full
    assert len(log._jump_moments) == 1


@pytest.mark.parametrize(
    "h,mu,sigma", [(6, 0.02, 0.001), (12, 0.8, 0.003), (8, 0.5, 0.005)]
)
def test_hopeless_banded_recurrence_stops_early(h, mu, sigma):
    for derivatives in (False, True):
        start = time.perf_counter()
        with pytest.raises(ArithmeticError, match="check"):
            gb.gaussian_banded_half(48, h, mu, sigma, derivatives=derivatives)
        assert time.perf_counter() - start < 0.03
        fallback = log_algebra._banded_half(24, h, mu, sigma, 5e-13, derivatives)
        real = log_algebra._real_half(24, h, mu, sigma, 5e-13, derivatives)
        np.testing.assert_array_equal(fallback, real)


def test_slowly_converging_banded_law_still_succeeds():
    _, diag = gb.gaussian_banded_half(80, 8, 0.5, 0.03, derivatives=True)
    assert diag.cutoff >= 3072 and max(diag.tail_bound) <= 5e-13
