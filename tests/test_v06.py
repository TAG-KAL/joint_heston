"""Regression checks of the new integrated functionality, finite not continuum."""

from dataclasses import replace

import numpy as np
import pytest

from joint_heston import *
from joint_heston.differentiation.structural import from_natural, natural_vector
from joint_heston.pricing.accumulator import variance_insertion_weights

P = benchmark()
V = (0.028, 0.018)
SET = {"log_modes": 8, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}
FS = {"log_modes": 8, "log_scale": 12.0, "jump_nodes": 16}


def pr(P=P, n=3, **kw):
    return PricingEngine(Engine(P, n), **(SET | kw))


def test_joint_curvature_stationary_moving_nodes():
    q = Quote(Option(100, 0.1), 100, V, 3.0, 0.3)
    f = Quote(LinearPerpetual((0, 0.08, -0.04)), 100, V, 0.05, 0.1, "funding")
    data = MarketData(
        returns=(0.01, -0.01),
        durations=(0.03, 0.03),
        quotes=(q,),
        concurrent_quotes={0: (q, f)},
        quote_covariances={0: np.array([[0.09, 0.003], [0.003, 0.01]])},
    )
    c = JointCalibration(P, data, n=3, pricing_settings=SET, filter_settings=FS)
    names = ("log_shape1", "log_scale2")
    x = c.chart.encode(P)
    D = np.eye(len(x))[[c.chart.names.index(k) for k in names]]
    h = 1e-4
    loss = lambda y: c.evaluate(c.chart.decode(y)).loss
    r = c.curvature(free=names, method="analytic")
    g = np.array([(loss(x + h * d) - loss(x - h * d)) / (2 * h) for d in D])
    H = np.array(
        [
            [
                (
                    loss(x + h * (d + e))
                    - loss(x + h * (d - e))
                    - loss(x + h * (e - d))
                    + loss(x - h * (d + e))
                )
                / (4 * h * h)
                for e in D
            ]
            for d in D
        ]
    )
    np.testing.assert_allclose(g, r.gradient, atol=3e-7)
    np.testing.assert_allclose(H, r.matrix, atol=3e-5)
    np.testing.assert_allclose(
        c.analytic_jacobian(free=names)[2], r.gradient, atol=1e-9
    )


def test_joint_curvature_periodic_funding_and_variance():
    q = Quote(VarianceSwap(0.1), 100, V, 0.06, 0.01, "variance")
    f = Quote(
        PeriodicFunding(LinearPerpetual((0.001, 0.08, -0.04)), 0.03),
        100,
        V,
        0.03,
        0.1,
        "funding",
    )
    data = MarketData(
        quotes=(q, f),
        returns=(0.01,),
        durations=(0.03,),
        initial_variance=V,
        concurrent_quotes={0: (q, f)},
    )
    cal = JointCalibration(P, data, n=3, pricing_settings=SET, filter_settings=FS)
    names = ("log_shape1", "log_kappa_q1")
    r = cal.curvature(free=names, method="analytic")
    x = cal.chart.encode(P)
    h = 1e-4
    D = np.eye(len(x))[[cal.chart.names.index(k) for k in names]]
    fd = np.array(
        [
            (
                cal.evaluate(cal.chart.decode(x + h * d)).loss
                - cal.evaluate(cal.chart.decode(x - h * d)).loss
            )
            / (2 * h)
            for d in D
        ]
    )
    np.testing.assert_allclose(fd, r.gradient, atol=1e-6)


def test_killed_barrier_structural_second():
    c = ContinuousBarrier(Option(100, 0.08), lower=80, upper=120, rebate=0.1)
    d, e = np.eye(19)[[0, 16]]
    x = natural_vector(P)
    h = 2e-5
    p = pr()
    kw = {"modes": 10, "nodes": 32}
    r = p.structural_second(c, 100, V, d, e, **kw)
    assert abs(r.value - p.price(c, 100, V, barrier_modes=10, barrier_nodes=32)) < 1e-9
    plus = pr(from_natural(P, x + h * e)).structural_sensitivity(c, 100, V, d, **kw)
    minus = pr(from_natural(P, x - h * e)).structural_sensitivity(c, 100, V, d, **kw)
    assert abs(r.mixed - (plus.derivative - minus.derivative) / (2 * h)) < 2e-6


def test_analytic_optimizer_in_joint_workflow():
    p = pr()
    o = Option(100, 0.1)
    q = Quote(o, 100, V, p.price(o, 100, V), 0.1)
    f = Quote(LinearPerpetual((0, 0.08, -0.04)), 100, V, 0.04, 0.2, "funding")
    data = MarketData(
        quotes=(q,),
        returns=(0.01,),
        durations=(0.03,),
        initial_variance=V,
        concurrent_quotes={0: (f,)},
    )
    c = JointCalibration(P, data, n=3, pricing_settings=SET, filter_settings=FS)
    r = c.fit(["log_kappa_q1"], bounds=[(0.5, 2.0)], maxiter=8, gradient="analytic")
    assert np.isfinite(r.objective)
    assert r.objective <= c.evaluate().loss + 1e-8
    assert "Analytic finite joint" in r.diagnostics["gradient_method"]


def test_constrained_obstacle_enforces_sampled_inequality():
    p = pr(log_modes=12, quad_nodes=64, jump_nodes=24)
    r = solve_obstacle(
        p,
        American(100, 0.1, "put"),
        100,
        V,
        steps=8,
        collocation_points=31,
        refine=True,
    )
    assert r.value >= max(r.european, r.intrinsic) - 1e-6
    assert r.sampled_obstacle_violation < 1.1e-7
    assert r.time_refinement_change is not None
    assert r.sampled_upper_violation < 1e-7
    q = pr(replace(P, q=0))
    assert (
        solve_obstacle(q, American(100, 0.1, "call"), 100, V).status
        == "NO_EARLY_EXERCISE_THEOREM"
    )


def test_last_fixing_elimination_and_zero_weight_schedule():
    p = pr(log_modes=16, quad_nodes=64)
    c = ArithmeticAsian(100, (0.05, 0.1), "put", weights=(0.5, 0.5))
    a = p.price(c, 100, V, accumulator_nodes=5)
    b = p.price(c, 100, V, accumulator_nodes=60)
    assert a == b
    assert 0 < a < 4
    assert p.last_path.status == "LAST_FIXING_ELIMINATED"
    call = p.price(replace(c, kind="call"), 100, V)
    parity = np.exp(-P.r * 0.1) * (
        50 * (np.exp((P.r - P.q) * 0.05) + np.exp((P.r - P.q) * 0.1)) - 100
    )
    assert abs(call - a - parity) < 1e-12
    zero = ArithmeticAsian(100, (0.05, 0.1), "put", weights=(1.0, 0.0))
    expected = p.price(Option(100, 0.05, "put"), 100, V) * np.exp(-P.r * 0.05)
    assert p.price(zero, 100, V) == expected
    grid = ArithmeticAsian(100, (0.02, 0.05, 0.1), "put")
    assert 0 < p.price(grid, 100, V, accumulator_nodes=10) < 4


def test_bounded_variance_insertion_support():
    from scipy.integrate import quad

    from joint_heston.direct import LogLaguerre

    L = LogLaguerre(5, 8.0)
    grid = np.linspace(0, 0.02, 8)
    W = variance_insertion_weights(L, grid, 24)
    i, j, k = 1, 3, 2
    h = grid[1] - grid[0]
    fn = lambda r: L.values(-r)[k] * max(0.0, 1 - abs(grid[i] + r * r - grid[j]) / h)
    num = quad(
        fn,
        -np.sqrt(grid[-1] - grid[i]),
        np.sqrt(grid[-1] - grid[i]),
        epsabs=1e-10,
        points=[0.0, *np.sqrt(grid[i:] - grid[i]), *-np.sqrt(grid[i:] - grid[i])],
    )[0]
    assert abs(W[i, j, k] - num) < 1e-9
    assert not np.any(W[-1])


def test_guarded_positive_filter_occupancy_and_rejection():
    F = GuardedGridFilter(
        Engine(P, 3),
        counts=(7, 7),
        include=V,
        substeps=2,
        return_points=101,
        return_extent=0.8,
        max_entries=4_000_000,
        max_mass_loss=0.05,
    )
    H = F.run([0.01, -0.02], 0.025, F.initial(V))
    assert "IMPLICIT_SQRT" in H.status
    assert max(d.predictive_variance_exit for d in H.diagnostics) < 1e-4
    assert max(d.worst_row_variance_exit for d in H.diagnostics) > 0.3
    assert np.linalg.eigvalsh(H.smoothed_covariances).min() > -1e-12
    F.max_predictive_exit = 0.0
    F.max_conditioned_exit = 0.0
    with pytest.raises(FilterAccuracyError):
        F.run([0.01, -0.02], 0.025, F.initial(V))


def test_cross_margin_isolated_equivalence_and_liquidation():
    c = LinearPerpetual()
    terms = MarginTerms(0.2, 0.1, 0.01, notional_at="start")
    F = np.array([[100.0, 95.0, 70.0, 110.0], [100.0, 105.0, 107.0, 110.0]])
    t = np.array([0.0, 0.1, 0.2, 0.3])
    rates = np.array([0.0, 0.06, 0.0])
    mask = np.array([False, True, False])
    a = settle_margin(c, F, F, t, 1.0, 22.0, terms, rates, mask)
    b = settle_cross_margin(
        [MarginLeg(c, 1.0, "cash", terms)],
        [Wallet("cash", 22.0)],
        F[:, :, None],
        t,
        {"cash": 1.0},
        rates[:, None],
        mask[:, None],
    )
    np.testing.assert_allclose(a.collateral, b.balances[:, :, 0])
    np.testing.assert_array_equal(a.liquidation_index, b.liquidation_index[:, 0])
    assert b.liquidated[0] and not b.liquidated[1]


def test_cross_margin_shared_wallet_haircut_priority():
    c = LinearPerpetual()
    ic = AnchoredInversePerpetual(face=100)
    terms = MarginTerms(0.2, 0.1, 0.0, notional_at="start")
    legs = [
        MarginLeg(c, 1.0, "cash", terms, priority=0),
        MarginLeg(ic, -1.0, "coin", terms, priority=1),
    ]
    F = np.array([[100, 100], [70, 70], [50, 50]], float)
    w = [Wallet("cash", 35), Wallet("coin", 0.15, 0.1)]
    fx = {"cash": 1, "coin": F[:, 0]}
    L = settle_cross_margin(legs, w, F, [0, 0.1, 0.2], fx)
    np.testing.assert_allclose(L.equity[0], [50, 45.5, 42.5])
    assert not L.liquidated[0]
    assert L.eligible_equity[0, 0] == 48.5
    # Priority liquidation with two long positions: close first leg only if enough collateral remains.
    legs = [
        MarginLeg(c, 1.0, "cash", terms, priority=0),
        MarginLeg(c, 1.0, "cash", terms, priority=1),
    ]
    marks = np.array([[100, 100], [82, 82], [100, 100]], float)
    L = settle_cross_margin(
        legs,
        [Wallet("cash", 48.0)],
        marks,
        [0, 0.1, 0.2],
        {"cash": 1},
        liquidation="priority",
    )
    assert L.liquidation_index[0, 0] == 1
    assert L.liquidation_index[0, 1] == -1
    assert L.open_positions[0, 1, 1] == 1


def test_common_path_margin_scenario_and_candidate_selection():
    p = pr()
    legs = [
        MarginLeg(LinearPerpetual((0, 0.08, -0.04)), 1.0, "cash"),
        MarginLeg(AnchoredInversePerpetual(face=100), -0.5, "coin"),
    ]
    w = [Wallet("cash", 50), Wallet("coin", 0.1, 0.1)]
    r = cross_margin_scenarios(
        p, legs, w, 100, V, 0.03, paths=64, steps=6, seed=3, underlying_currency="coin"
    )
    assert r.marks.shape == (64, 7, 2)
    assert r.risk.gains.shape == (64,)
    best, rows = select_cross_margin(
        legs,
        w,
        [[0.0, 0.0], [1.0, -0.5], [20.0, 20.0]],
        r.marks,
        r.paths.times,
        r.conversion,
        r.funding_rates,
        r.funding_mask,
        max_liquidation=1.0,
    )
    assert best is not None and not rows[-1].feasible


def test_verification_and_strict_price_gate():
    c = JointCalibration(
        P,
        MarketData(quotes=(Quote(Option(100, 0.1), 100, V, 3.0, 0.2),)),
        n=3,
        pricing_settings=SET,
    )
    R = c.verify(
        configurations=({"n": 4}, {"n": 5}),
        policy=ValidationPolicy(residual_tolerance=1e-12),
    )
    assert R.status == "CONVERGENCE_UNVERIFIED"
    assert len(R.rows) == 3
    p = pr()
    with_controls = {"american_method": "obstacle", "max_dim": 10}
    with pytest.raises(NumericalAccuracyError) as e:
        p.price_checked(American(100, 0.1, "put"), 100, V, controls=with_controls)
    assert e.value.report.status == "CONVERGENCE_UNVERIFIED"
