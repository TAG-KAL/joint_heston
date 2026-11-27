from dataclasses import replace

import numpy as np
import pytest

from joint_heston import *
from joint_heston.differentiation.general import generator_direction
from joint_heston.differentiation.structural import from_natural, natural_vector
from joint_heston.pricing.path_spectral import squared_return_coefficients

P = benchmark()
V = (0.028, 0.018)
SET = {"log_modes": 12, "log_scale": 8, "quad_nodes": 64, "jump_nodes": 32}


def pr(p=P, n=3, **settings):
    return PricingEngine(Engine(p, n, density_nodes=10), **(SET | settings))


def test_all_intermediate_structural_generator_directions():
    E = Engine(P, 3, 10)
    A = Arguments(z=3j, omega=0.4, xi=0.1, gamma=(0.02, -0.1, 0.03))
    x = natural_vector(P)
    for i in range(19):
        d = np.eye(19)[i]
        h = 2e-6 * max(abs(x[i]), 0.1)
        ep = Engine(from_natural(P, x + h * d), 3, 10)
        em = Engine(from_natural(P, x - h * d), 3, 10)
        fd = (ep.operators(A)[1][0].dense() - em.operators(A)[1][0].dense()) / (2 * h)
        g = generator_direction(E, A, d)[0].dense()
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=3e-7)


def test_transform_structural_second_including_density():
    E = Engine(P, 3, 8)
    x = natural_vector(P)
    d, e = np.eye(19)[[1, 2]]
    h = 2e-6
    for A in (Arguments(z=3j, omega=1), Arguments(z=3j, omega=0.4, xi=0.1)):
        ep = Engine(from_natural(P, x + h * e), 3, 8)
        em = Engine(from_natural(P, x - h * e), 3, 8)
        r = E.second(A, 0.04, V, d, e)
        fd = (
            ep.sensitivity(A, 0.04, V, direction=d).derivative
            - em.sensitivity(A, 0.04, V, direction=d).derivative
        ) / (2 * h)
        assert abs(r.value - E.evaluate(A, 0.04, V).value) < 1e-11
        assert abs(r.mixed - fd) < 3e-6
        assert (
            abs(r.first_x - E.sensitivity(A, 0.04, V, direction=d).derivative) < 1e-10
        )
        rev = E.second(A, 0.04, V, e, d)
        assert abs(r.mixed - rev.mixed) < 1e-10


def test_restricted_derivative_and_hessian():
    R = P.restricted()
    E = Engine(R, 3, 8)
    A = Arguments(z=3j, omega=0.6)
    x = natural_vector(R)
    d = np.eye(19)[18]
    h = 1e-5
    pp = Engine(from_natural(R, x + h * d), 3, 8)
    pm = Engine(from_natural(R, x - h * d), 3, 8)
    r = E.second(A, 0.04, V, d)
    assert (
        abs(
            r.first_x
            - (pp.evaluate(A, 0.04, V).value - pm.evaluate(A, 0.04, V).value) / (2 * h)
        )
        < 1e-7
    )
    assert (
        abs(
            r.mixed
            - (
                pp.sensitivity(A, 0.04, V, direction=d).derivative
                - pm.sensitivity(A, 0.04, V, direction=d).derivative
            )
            / (2 * h)
        )
        < 1e-6
    )


def test_direct_second_and_state_greeks():
    p = pr()
    o = Option(100, 0.1, "put")
    x = natural_vector(P)
    d, e = np.eye(19)[[16, 17]]
    h = 1e-5
    pp = pr(from_natural(P, x + h * e))
    pm = pr(from_natural(P, x - h * e))
    r = direct_second(p.options, o, 101, V, d, e)
    fd = (
        direct_sensitivity(pp.options, o, 101, V, d).derivative
        - direct_sensitivity(pm.options, o, 101, V, d).derivative
    ) / (2 * h)
    assert abs(r.value - p.price(o, 101, V)) < 1e-9
    assert abs(r.mixed - fd) < 1e-5
    a = p.greeks(o, 101, V)
    b = p.greeks(o, 101, V, method="difference", spot_step=1e-5, variance_step=1e-6)
    assert abs(a["delta"] - b["delta"]) < 1e-7
    np.testing.assert_allclose(
        a["variance_gradient"], b["variance_gradient"], rtol=1e-6
    )
    assert p.greeks(o, 100, V)["status"] == "ONE_SIDED_AT_BASIS_JOIN"


def test_event_analytic_tangents():
    p = pr()
    d = np.eye(19)[1]
    x = natural_vector(P)
    h = 1e-5
    pp = pr(from_natural(P, x + h * d))
    pm = pr(from_natural(P, x - h * d))
    for c in (
        Option(100, 0.1, "put", exercise=(0.05,)),
        Barrier(Option(100, 0.1, "call"), (0.05, 0.1), upper=120, rebate=0.5),
    ):
        r = direct_sensitivity(p.options, c, 100, V, d)
        assert abs(r.value - p.price(c, 100, V)) < 1e-9
        assert (
            abs(r.derivative - (pp.price(c, 100, V) - pm.price(c, 100, V)) / (2 * h))
            < 2e-6
        )


def test_batched_propagation_matches_single():
    s = pr().options.solver(False)
    x = [
        s.terminal(lambda z: -np.expm1(np.minimum(z, 0.0)), 1.0, 0.0),
        s.terminal(lambda z: np.ones_like(z) * 0.4, 0.4, 0.4),
        s.terminal(lambda z: 0.3 + 0.4 * (z > 0), 0.3, 0.7),
    ]
    y = s.propagate_many(x, 0.04)
    for a, b in zip(y, x):
        c = s.propagate(b, 0.04)
        np.testing.assert_allclose(
            a.coefficients, c.coefficients, rtol=1e-7, atol=1e-10
        )
        assert a.left == c.left and a.right == c.right


def test_american_penalty_and_no_dividend_limit():
    p = pr(log_modes=16)
    c = American(100, 0.1, "put")
    r = refine_american(p, c, 100, V, penalty=120)
    assert r.value >= r.european - 0.04
    assert r.value >= r.intrinsic
    assert r.steps > 0 and r.refinement_change is not None
    q = pr(replace(P, q=0))
    r = solve_american(q, American(100, 0.1, "call"), 100, V)
    assert r.status == "NO_EARLY_EXERCISE_THEOREM"
    assert r.value == r.european


def test_asian_and_discrete_lookback():
    p = pr(log_modes=20, quad_nodes=96)
    a = ArithmeticAsian(100, (0.1,), "put")
    assert p.price(a, 100, V) == p.price(Option(100, 0.1, "put"), 100, V)
    a = ArithmeticAsian(100, (0.05, 0.1), "put")
    put = p.price(a, 100, V, accumulator_nodes=24)
    call = p.price(replace(a, kind="call"), 100, V, accumulator_nodes=24)
    parity = np.exp(-P.r * 0.1) * (
        50 * (np.exp((P.r - P.q) * 0.05) + np.exp((P.r - P.q) * 0.1)) - 100
    )
    assert abs(call - put - parity) < 1e-10
    assert 0 < put < 4
    l = DiscreteLookback(100, (0.05, 0.1), "put")
    price = p.price(l, 100, V, nodes=8)
    assert price > put
    assert np.isfinite(price)


def test_continuous_path_contracts():
    p = pr()
    a = ContinuousAsian(100, 0.06, "put")
    v = p.price(a, 100, V, fixings=2, accumulator_nodes=10)
    assert np.isfinite(v)
    assert p.last_path.status == "CONTINUOUS_AVERAGE_TIME_QUADRATURE"
    b = ContinuousLookback(100, 0.05, "put")
    v = p.price(b, 100, V, nodes=4, barrier_modes=12, barrier_nodes=64)
    assert v > 0
    assert p.last_path.status == "CONTINUOUS_KILLED_TAIL_INTEGRAL"


def test_discrete_and_continuous_variance_options():
    p = pr()
    c = DiscreteVariance((0, 0.05), 0.06)
    a, b = p.engine.evaluation(V)
    mean = (a @ squared_return_coefficients(p.engine, 0.05) @ b) / 0.05
    assert abs(p.price(c, 100, V) - np.exp(-P.r * 0.05) * (mean - 0.06)) < 1e-9
    for c in (
        DiscreteVariance((0, 0.05, 0.1), 0.06, "put"),
        VarianceOption(0.1, 0.06, "put"),
    ):
        put = p.price(c, 100, V, accumulator_nodes=20)
        call = p.price(replace(c, kind="call"), 100, V, accumulator_nodes=20)
        assert 0 <= put <= 0.06
        assert 0 <= call
        if isinstance(c, DiscreteVariance):
            swap = p.price(replace(c, kind="swap"), 100, V)
        else:
            swap = np.exp(-P.r * 0.1) * (
                p.variance_strikes(0.1, np.array([V]))[0] - 0.06
            )
        assert abs(call - put - swap) < 1e-10


def test_positive_filter_guard_and_smoothing():
    f = PositiveReturnFilter(
        Engine(P, 3),
        log_modes=12,
        return_extent=0.8,
        return_points=201,
        max_repair=0.01,
    )
    with pytest.raises(ValueError, match="repair exceeds"):
        f.kernel(0.04)
    f.max_repair = 1.0
    K, d, T = f.kernel(0.04)
    assert np.min(K) >= 0 and d.maximum_repair_l1 > 0.01
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-12)
    H = f.run(
        [0.01, -0.02],
        0.04,
        f.initial(V),
        {1: lambda v: -((v[:, 0] - 0.03) ** 2) / 0.001},
    )
    assert np.min(H.filtered) >= 0 and np.min(H.smoothed) >= 0
    np.testing.assert_allclose(H.smoothed.sum(1), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(H.smoothed_covariances).min() > -1e-12
    assert np.isclose(H.log_likelihood, sum(H.log_evidence))


def test_quanto_and_collateral_conventions():
    p = pr()
    o = Option(100, 0.1, "call")
    fx = FXOverlay(0.06, 0.0, conversion=1.2)
    assert np.isclose(
        p.price(QuantoEuropean(o, fx), 100, V),
        p.price(o, 100, V) * 1.2 * np.exp(-(0.06 - P.r) * 0.1),
    )
    fx = FXOverlay(0.06, 0.2, (0.15, 0.05, 0.1, -0.05), 1.2)
    c = LinearPerpetual((0.001, 0.1, -0.03), 2.0)
    shift = fx.state_drift_shift(P, V)
    q = QuantoPerpetual(c, fx)
    assert np.isclose(
        q.funding_rate(P, V) - c.funding_rate(P, V),
        shift[0] + np.dot(c.basis[1:], shift[1:]),
    )
    assert p.price(QuantoEuropean(o, fx), 100, V) > 0
    with pytest.raises(ValueError):
        FXOverlay(0.04, 0.1, (0.99, 0.99, 0.99, 0.99)).validate(P)
    t = [0, 0.1, 0.2, 0.3]
    F = [100, 100, 100, 100]
    r = settle_margin(
        LinearPerpetual(),
        F,
        F,
        t,
        1,
        25,
        MarginTerms(notional_at="start", funding_cap=0.1),
        [0.3, 0.3, 0.3],
        [False, False, True],
    )
    assert np.isclose(r.funding.sum(), 3)
    assert np.isclose(r.collateral[0, -1], 22)
    r = settle_margin(
        LinearPerpetual(),
        [100, 90, 50, 120],
        [100, 90, 50, 120],
        t,
        1,
        25,
        MarginTerms(),
    )
    assert (
        r.liquidation_index[0] == 2 and not r.active[0, -1] and r.variation[0, -1] == 0
    )
    inv = AnchoredInversePerpetual(face=100)
    r = settle_margin(inv, [100, 110], [100, 110], [0, 0.1], 1, 0.3, MarginTerms())
    assert np.isclose(r.collateral[0, -1], 0.3 + 100 * (0.01 - 1 / 110))


def test_chart_and_observed_hessian():
    chart = Coordinates(P, True)
    x = chart.encode(P)
    d = np.eye(len(x))[chart.names.index("log_shape1")]
    h = 1e-5
    np.testing.assert_allclose(
        chart.direction(x, d),
        (
            natural_vector(chart.decode(x + h * d))
            - natural_vector(chart.decode(x - h * d))
        )
        / (2 * h),
        rtol=1e-7,
        atol=1e-9,
    )
    p = pr()
    o = Option(100, 0.1, "call")
    data = MarketData(quotes=(Quote(o, 101, V, 4.0, 0.1),))
    cal = JointCalibration(P, data, n=3, pricing_settings=p.settings)
    names = ("log_kappa_q1", "log_lambda_q")
    r = cal.curvature(free=names)
    num = cal.curvature(free=names, method="difference", step=1e-4)
    np.testing.assert_allclose(r.matrix, num.matrix, rtol=2e-5, atol=1e-5)


def test_csv_loader_and_margin_scenarios(tmp_path):
    s = tmp_path / "s.csv"
    q = tmp_path / "q.csv"
    s.write_text("timestamp,spot\n2026-01-01,100\n2026-01-02,101\n2026-01-03,99\n")
    q.write_text(
        "timestamp,spot,value,error_scale,quantity,scope,instrument_id,strike,maturity\n2026-01-02,101,3,0.1,price,concurrent,X,100,0.1\n"
    )
    data = load_market_data(
        s,
        q,
        lambda r: Option(float(r["strike"]), float(r["maturity"])),
        initial_variance=V,
    )
    assert len(data.returns) == 2 and len(data.concurrent_quotes[0]) == 1
    assert np.isclose(data.durations[0], 1 / 365)
    r = margin_scenarios(
        pr(), LinearPerpetual(), 100, V, 0.05, 1, 25, paths=64, steps=8
    )
    assert len(r.gains) == 64 and np.isfinite(r.gains).all()
    assert 0 <= r.liquidation_probability <= 1


def test_contract_refinement_reports_status():
    p = pr(n=2, log_modes=6, quad_nodes=24, jump_nodes=16)
    r = refine_contract(p, Option(100, 0, "put"), 100, V, levels=3)
    assert r.status == "REFINEMENT_TOLERANCE_MET" and r.value == 0


def test_positive_grid_convolution_and_likelihood():
    F = PositiveGridFilter(
        Engine(P, 2),
        return_extent=0.8,
        return_points=101,
        shock_nodes=5,
        substeps=2,
        max_mass_loss=0.05,
    )
    K, d, T = F.kernel(0.025)
    assert K.min() >= 0
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-12)
    assert d.maximum_return_mass_loss < 0.05
    h = F.run([0.01, -0.02], 0.025, F.initial(V))
    assert h.status == "POSITIVE_EULER_GRID_APPROXIMATION"
    assert np.linalg.eigvalsh(h.smoothed_covariances).min() > -1e-12
