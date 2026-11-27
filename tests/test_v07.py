"""v0.7 regression and independent finite comparisons."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gamma

from joint_heston import *
from joint_heston.differentiation.structural import from_natural, natural_vector
from joint_heston.direct import Tensor3
from joint_heston.pricing.homogeneous_asian import homogeneous_state

P = benchmark()
V = (0.028, 0.018)
SET = {"log_modes": 10, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}


def pr(P=P, n=3, **kw):
    return PricingEngine(Engine(P, n), **(SET | kw))


def test_batch_tensor_action_and_adjoint():
    rng = np.random.default_rng(17)
    shape = (2, 3, 4)
    abc = [rng.normal(size=(s, s)) for s in shape]
    G = Tensor3(shape, [(0.3, abc), (-0.6, [a.T for a in abc])])
    X = rng.normal(size=(G.size, 7))
    Y = rng.normal(size=X.shape)
    np.testing.assert_allclose(
        G.batch_action(X), np.column_stack([G.action(x) for x in X.T]), atol=1e-13
    )
    np.testing.assert_allclose(
        G.batch_action(Y, True),
        np.column_stack([G.action(y, True) for y in Y.T]),
        atol=1e-13,
    )
    assert (
        abs(np.sum(Y * G.batch_action(X)) - np.sum(X * G.batch_action(Y, True))) < 1e-12
    )


def test_implicit_vi_known_solution_and_guard():
    A = np.array([[2.0, 0.3], [-0.2, 1.5]])
    V = np.eye(2)
    rhs = np.array([-1.0, 2.0])
    s = ImplicitVI(A, V, [0, 0], [1, 1], tolerance=1e-9)
    x, _u, info = s.solve(rhs)
    np.testing.assert_allclose(x, [0, 1], atol=2e-9)
    assert max(info[:3]) <= 1e-9
    with pytest.raises(ComplementarityError):
        ImplicitVI(-np.eye(2), V, [0, 0])


def test_implicit_american_finite_kkt_and_holdout():
    p = pr(n=2, log_modes=8)
    c = American(100, 0.1, "put")
    r = solve_implicit_obstacle(
        p, c, 100, V, steps=8, collocation_points=13, tolerance=1e-4
    )
    assert r.sampled_obstacle_violation < 1.1e-4
    assert r.stationarity_residual <= 1e-6
    assert r.complementarity_residual <= 1e-6
    assert r.validation_obstacle_violation >= 0
    assert (
        p.price(
            c,
            100,
            V,
            american_method="implicit",
            exercise_steps=8,
            collocation_points=13,
            obstacle_tolerance=1e-4,
        )
        == r.value
    )
    r = solve_implicit_obstacle(pr(replace(P, q=0)), American(100, 0.1, "call"), 100, V)
    assert r.status == "NO_EARLY_EXERCISE_THEOREM"


def test_positive_stopping_brackets():
    r = positive_american(
        pr(),
        American(100, 0.1, "put"),
        100,
        V,
        steps=8,
        counts=(5, 5),
        log_points=81,
        log_extent=0.6,
    )
    assert 0 <= r.european_lower <= r.lower <= r.upper <= 100
    assert r.european_upper <= r.upper + 1e-12
    assert r.lower >= r.intrinsic


def test_homogeneous_asian_parity_known_fixing_and_cache():
    p = pr()
    c = ArithmeticAsian(
        100, (0.0, 0.03, 0.06, 0.1), "put", weights=(0.2, 0.2, 0.3, 0.3), accrued=2.0
    )
    a = p.price(c, 100, V)
    d = replace(c, monitoring=c.monitoring[1:], weights=c.weights[1:], accrued=22.0)
    assert a == p.price(d, 100, V)
    call = p.price(replace(c, kind="call"), 100, V)
    mean = c.accrued + 100 * np.dot(
        c.weights, np.exp((P.r - P.q) * np.array(c.monitoring))
    )
    assert abs(call - a - np.exp(-P.r * 0.1) * (mean - 100)) < 1e-12
    _s, h = homogeneous_state(p, list(zip(d.monitoring, d.weights)), 0.1)
    assert homogeneous_state(p, list(zip(d.monitoring, d.weights)), 0.1)[1] is h
    assert 0 < a < 100
    cc = ContinuousAsian(100, 0.1, "call")
    cp = replace(cc, kind="put")
    z = P.r - P.q
    assert (
        abs(
            p.price(cc, 100, V, fixings=4)
            - p.price(cp, 100, V, fixings=4)
            - np.exp(-P.r * 0.1) * 100 * (np.expm1(z * 0.1) / (z * 0.1) - 1)
        )
        < 1e-12
    )


def test_asian_analytic_curvature_and_joint_quote():
    p = pr()
    c = ArithmeticAsian(100, (0.03, 0.06, 0.1), "put")
    d, e = np.eye(19)[[1, 16]]
    x = natural_vector(P)
    h = 1e-5
    r = p.structural_second(c, 100, V, d, e)
    assert abs(r.value - p.price(c, 100, V)) < 1e-10
    plus = pr(from_natural(P, x + h * e))
    minus = pr(from_natural(P, x - h * e))
    assert (
        abs(r.first_y - (plus.price(c, 100, V) - minus.price(c, 100, V)) / (2 * h))
        < 1e-6
    )
    assert (
        abs(
            r.mixed
            - (
                plus.structural_sensitivity(c, 100, V, d).derivative
                - minus.structural_sensitivity(c, 100, V, d).derivative
            )
            / (2 * h)
        )
        < 1e-7
    )
    q = Quote(c, 100, V, 2.0, 0.2)
    cal = JointCalibration(P, MarketData(quotes=(q,)), n=3, pricing_settings=SET)
    g = cal.curvature(free=("log_kappa_q1",), method="analytic")
    xx = cal.chart.encode(P)
    i = cal.chart.names.index("log_kappa_q1")
    dx = np.eye(len(xx))[i] * 1e-4
    fd = (
        cal.evaluate(cal.chart.decode(xx + dx)).loss
        - cal.evaluate(cal.chart.decode(xx - dx)).loss
    ) / 2e-4
    assert abs(fd - g.gradient[0]) < 1e-6


def test_gamma_cell_integrals_and_probability_guard():
    e = Engine(P, 5)
    b = e.bases[0]
    edges = np.r_[0.0, gamma.ppf([0.25, 0.5, 0.75], b.k, scale=b.s), np.inf]
    I = gamma_cell_integrals(b, edges)
    np.testing.assert_allclose(I.sum(1), [1, 0, 0, 0, 0], atol=1e-14)
    for j in range(4):
        a, c = edges[j : j + 2]
        q = quad(
            lambda x: float(b.values(x)[2]) * gamma.pdf(x, b.k, scale=b.s),
            a,
            c,
            epsabs=1e-11,
        )[0]
        assert abs(q - I[2, j]) < 1e-9
    F = CellLaguerreFilter(
        Engine(P, 3),
        counts=(4, 4),
        log_modes=12,
        log_scale=12,
        jump_nodes=16,
        return_points=61,
        max_predictive_repair=2,
        max_conditioned_repair=2,
    )
    H = F.run([0.01, -0.02], 0.025, F.initial(V))
    assert (
        np.min(H.filtered) >= 0
        and np.linalg.eigvalsh(H.smoothed_covariances).min() >= -1e-12
    )
    F.max_predictive_repair = 0.0
    with pytest.raises(FilterAccuracyError):
        F.run([0.01], 0.025, F.initial(V))


def test_independent_filter_refinement_and_linear_bin():
    e = Engine(P, 3)
    F = GuardedGridFilter(
        e,
        counts=(5, 5),
        include=V,
        return_points=61,
        return_extent=0.6,
        return_interpolation="linear",
        max_mass_loss=0.1,
    )
    H = F.run([0.011, -0.021], 0.025, F.initial(V))
    assert np.min(H.filtered) >= 0
    assert np.isfinite(H.log_likelihood)
    cfg = [
        {
            "method": "laguerre",
            "n": 3,
            "log_modes": m,
            "log_scale": 12,
            "jump_nodes": 16,
        }
        for m in (8, 10, 12)
    ]
    r = refine_filter(P, [0.01, -0.02], 0.025, cfg, V, log_tolerance=1e-12)
    assert r.status == "CONVERGENCE_UNVERIFIED"


def test_venue_tiers_netting_fractional_and_funding_schedule():
    t = TierSchedule((MarginTier(100, 0.2, 0.1), MarginTier(np.inf, 0.3, 0.2)))
    I, M = t.requirements([50, 150])
    np.testing.assert_allclose(I, [10, 35])
    np.testing.assert_allclose(M, [5, 20])
    c = LinearPerpetual()
    legs = [
        MarginLeg(c, 1.0, "cash", MarginTerms(0.2, 0.1, 0, notional_at="start")),
        MarginLeg(c, -1.0, "cash"),
    ]
    pol = VenueMarginPolicy(tiers=(t, None), netting=(NettingGroup((0, 1), 0.5),))
    pol.validate(legs, ("cash",))
    assert pol.requirements([1, -1], [150, 100], legs) == (45.0, 25.0)
    pol = VenueMarginPolicy(lot_sizes=(0.1,))
    R = settle_cross_margin(
        legs[:1],
        [Wallet("cash", 22)],
        np.array([[100], [86], [100]]),
        [0, 0.1, 0.2],
        {"cash": 1.0},
        liquidation="fractional",
        policy=pol,
    )
    np.testing.assert_allclose(R.open_positions[0, :, 0], [1, 0.9, 0.9])
    np.testing.assert_allclose(R.closed_quantity[0, :, 0], [0, 0.1, 0])
    assert R.liquidated[0]
    assert R.eligible_equity[0, 1] >= R.maintenance_requirement[0, 1]
    r, m = FundingSchedule((0.2, 0.3), (0.01, 0.02)).on_grid([0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(r, [0, 0.05, 0.2])
    np.testing.assert_array_equal(m, [False, True, True])


def test_fx_sweep_accounting_and_risk_api():
    c = LinearPerpetual()
    legs = [MarginLeg(c, 1.0, "cash", MarginTerms(0.2, 0.1, 0, notional_at="start"))]
    policy = VenueMarginPolicy(fx_sweep=FXSweep({("coin", "cash"): 0.01}))
    w = [Wallet("cash", 1), Wallet("coin", 0.5)]
    F = np.array([[100], [80], [90]])
    t = [0, 0.1, 0.2]
    fx = {"cash": 1.0, "coin": [100, 80, 90]}
    R = cross_margin_risk(legs, w, F, t, fx, policy=policy)
    L = R.ledger
    assert abs(L.fx_costs[0, 1] - 19 * 0.01 / 0.99) < 1e-12
    assert abs(L.balances[0, 1, 0]) < 1e-12
    assert abs(L.equity[0, 1] - (21 - L.fx_costs[0, 1])) < 1e-12
    assert abs(np.dot(L.fx_transfers[0, 1], [1, 80]) + L.fx_costs[0, 1]) < 1e-12


def test_funding_rule_linear_inverse_gain_and_anchor():
    dt = 0.025
    carry = np.exp((P.r - P.q) * dt)
    E = Engine(P, 8)
    for kind, notional in [
        ("linear", "start"),
        ("linear", "end"),
        ("inverse", "start"),
        ("inverse", "end"),
    ]:
        r0 = (
            carry - 1
            if (kind, notional) in [("linear", "start"), ("inverse", "end")]
            else 1 - 1 / carry
        )
        rule = BasisFundingRule(
            dt, (r0, 0.0, 0.0, 0.0), 0.2, notional_at=notional, settlement=kind
        )
        r = solve_funding_rule(
            E, rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-7
        )
        np.testing.assert_allclose(r.basis, 1.0, atol=1e-10)
        assert (
            r.status == "FINITE_FIXED_POINT_ANCHOR_STABLE" and r.gain_residual < 1e-12
        )
    unanchored = replace(rule, slope=0.0)
    r = solve_funding_rule(
        E, unanchored, counts=(3, 3), repair_tolerance=0.1, max_iterations=20
    )
    assert r.status == "TRANSVERSALITY_UNVERIFIED" and r.anchor_change > 0.1
    finite = solve_funding_rule(
        E, rule, counts=(3, 3), repair_tolerance=0.1, periods=3, terminal_basis=1.1
    )
    assert finite.status == "FINITE_TERMINAL_ANCHOR" and finite.gain_residual < 1e-12


def test_feedback_perpetual_pricing_and_scenario_integration():
    rule = BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2, notional_at="start")
    c = FeedbackPerpetual(rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-7)
    p = pr(n=8)
    r = p.feedback_solution(c)
    assert r.status == "FINITE_FIXED_POINT_ANCHOR_STABLE"
    assert r.gain_residual < 1e-6
    assert p.price(c, 100, V) == r.mark(100, V)
    assert p.price(c, 100, V, quantity="funding") == r.funding_rate(V, True)
    assert p.feedback_solution(c) is r
    legs = [MarginLeg(c, 1.0, "cash")]
    R = cross_margin_scenarios(
        p,
        legs,
        [Wallet("cash", 50.0)],
        100,
        V,
        0.05,
        paths=20,
        steps=2,
        funding_mode="fair_periodic",
    )
    assert R.marks.shape == (20, 3, 1)
    assert R.funding_rates.shape == (20, 2, 1)


def test_gaussian_square_insertion_exact_and_variance_option_curvature():
    from scipy.stats import norm

    from joint_heston.pricing.variance_jump import gaussian_square_matrix

    grid = np.linspace(0, 0.02, 8)
    mu = -0.05
    sig = 0.12
    Q = gaussian_square_matrix(grid, mu, sig)
    np.testing.assert_allclose(Q.sum(1), 1, atol=1e-12)
    assert Q.min() >= -1e-12
    for i in (0, 3, 7):
        for j in range(len(grid)):
            eye = np.eye(len(grid))[j]
            f = lambda y, i=i, eye=eye: (
                np.interp(grid[i] + y * y, grid, eye) * norm.pdf(y, mu, sig)
            )
            cuts = np.sqrt(grid[i + 1 :] - grid[i])
            edges = np.r_[-np.inf, -cuts[::-1], 0, cuts, np.inf]
            expect = sum(
                quad(f, a, b, epsabs=1e-11)[0] for a, b in itertools.pairwise(edges)
            )
            assert abs(expect - Q[i, j]) < 1e-10
    p = pr()
    c = VarianceOption(0.08, 0.06, "put")
    d, e = np.eye(19)[[17, 16]]
    x = natural_vector(P)
    h = 1e-5
    r = p.structural_second(c, 100, V, d, e, accumulator_nodes=16)
    assert abs(r.value - p.price(c, 100, V, accumulator_nodes=16)) < 1e-12
    plus = pr(from_natural(P, x + h * e))
    minus = pr(from_natural(P, x - h * e))
    fd = (
        plus.structural_sensitivity(c, 100, V, d, accumulator_nodes=16).derivative
        - minus.structural_sensitivity(c, 100, V, d, accumulator_nodes=16).derivative
    ) / (2 * h)
    assert abs(r.mixed - fd) < 1e-7
    with pytest.raises(ValueError):
        p.structural_second(c, 100, V, d, e, variance_jump_method="quadrature")
