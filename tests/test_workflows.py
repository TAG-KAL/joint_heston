"""Independent identities and end-to-end functionality of v0.4."""

from dataclasses import replace

import numpy as np

from joint_heston import *
from joint_heston.core.measure_change import diffusion, loading
from joint_heston.differentiation.stationary import stationary_direction
from joint_heston.direct import Tensor3
from joint_heston.observations.scores import direct_filter_score
from joint_heston.observations.smoothing import quote_operator
from joint_heston.pricing.continuous import DirichletLogBasis
from joint_heston.spectral import Tensor
from joint_heston.spectral.radial import radial_density_matrix
from joint_heston.structural import from_natural, natural_vector

P = benchmark()
V = (0.028, 0.018)
S = 100.0
CFG = {"log_modes": 8, "log_scale": 8.0, "quad_nodes": 48, "jump_nodes": 16}


def price_engine(p=P, n=3):
    return PricingEngine(Engine(p, n, density_nodes=16), **CFG)


def test_extended_and_restricted_parameterization():
    for p in (P, P.restricted()):
        chart = Coordinates(p, True)
        x = chart.encode(p)
        q = chart.decode(x)
        assert len(x) == (18 if p.restricted_mode else 19)
        assert np.allclose(natural_vector(p), natural_vector(q))
        assert np.allclose(
            diffusion(q, V) @ loading(q, V), drift(q, V, "P") - drift(q, V, "Q")
        )
    chart = Coordinates(P.restricted())
    x = chart.encode(P.restricted())
    x[-1] = 3.0
    q = chart.decode(x)
    assert q.lambda_q > q.m - q.r + q.q and q.premium == 0


def test_pathwise_density_and_rv():
    v = np.array([V, V])
    dB = np.array([[0.02, -0.01, 0.01, -0.02], [-0.02, 0.02, 0.03, 0.01]])
    n = np.array([1, 2])
    y = np.array([-0.04, 0.08])
    dt = 0.03
    h = loading(P, v)
    x = log_density_increment(P, v, dB, n, y, dt, "P")
    q = log_density_increment(P, v, dB + h * dt, n, y, dt, "Q")
    assert np.allclose(x, q)
    sc = simulate_states(P, 100, V, 0.04, 256, 48, "P", 123, True)
    assert sc.spot.shape == (256, 49) and sc.variance.shape == (256, 49, 2)
    assert np.all(np.diff(sc.realized_variance(P), axis=1) >= -1e-12)
    assert np.isfinite(sc.log_density).all()


def test_matched_analytic_tangent_default_and_full():
    E = Engine(P, 4, density_nodes=16)
    a = Arguments(z=4j, omega=1, p=(0.1, -0.2))
    d = np.eye(19)[2]
    x = natural_vector(P)
    h = 1e-6
    for method in ("triangular", "full"):
        s = E.sensitivity(a, 0.05, V, direction=d, method=method)
        v = E.evaluate(a, 0.05, V, method).value
        assert abs(s.value - v) < 1e-12
        f = lambda p, method=method: (
            Engine(p, 4, density_nodes=16).evaluate(a, 0.05, V, method).value
        )
        fd = (f(from_natural(P, x + h * d)) - f(from_natural(P, x - h * d))) / (2 * h)
        assert abs(s.derivative - fd) < 1e-6
    a = replace(a, omega=0.5)
    s = E.sensitivity(a, 0.05, V, argument="omega")
    fd = (
        E.evaluate(replace(a, omega=0.5 + h), 0.05, V).value
        - E.evaluate(replace(a, omega=0.5 - h), 0.05, V).value
    ) / (2 * h)
    assert abs(s.derivative - fd) < 1e-7


def test_multivariate_jet_and_analytic_marginal():
    E = Engine(P, 4, density_nodes=16)
    t = 0.04
    a = Arguments(omega=1)
    j = E.jet(a, t, V, {"z": 2, "p1": 1})
    assert abs(j.value - 1) < 1e-12
    assert (
        abs(
            j.derivatives[(0, 1)]
            - (
                P.factor1.theta_q
                + (V[0] - P.factor1.theta_q) * np.exp(-P.factor1.kappa_q * t)
            )
        )
        < 1e-12
    )
    s = E.sensitivity(a, t, V, argument="z")
    assert abs(j.derivatives[(1, 0)] - s.derivative) < 1e-12
    assert (
        abs(
            j.cumulants[(1, 1)]
            - (j.derivatives[(1, 1)] - j.derivatives[(1, 0)] * j.derivatives[(0, 1)])
        )
        < 1e-12
    )
    dens = E.jet(Arguments(omega=0), t, V, {"omega": 2})
    assert dens.derivatives[(1,)].real < 0 and dens.cumulants[(2,)].real > 0


def test_radial_density_independent_projection():
    p = replace(P, factor2=Factor.natural(12, 0.9, 0.035, -0.45, 15))
    E = Engine(p, 4, density_nodes=64)
    a = radial_density_matrix(p, E.bases, 48)
    b = Tensor((4, 4), E.density).dense()
    assert np.max(abs(a - b)) < 2e-7


def test_realspace_analytic_tangent_all_coordinates():
    pr = price_engine()
    o = Option(100, 0.08)
    x = natural_vector(P)
    h = 2e-6
    for i in range(19):
        d = np.eye(19)[i]
        r = direct_sensitivity(pr.options, o, S, V, d)
        assert abs(r.value - pr.price(o, S, V)) < 1e-10
        fd = (
            price_engine(from_natural(P, x + h * d)).price(o, S, V)
            - price_engine(from_natural(P, x - h * d)).price(o, S, V)
        ) / (2 * h)
        assert abs(r.derivative - fd) < 2e-5


def test_continuous_killed_barrier():
    pr = price_engine(n=4)
    o = Option(100, 0.15)
    c = ContinuousBarrier(o, 80, 115)
    values = [
        pr.price(c, 100, V, barrier_modes=n, barrier_nodes=100) for n in (12, 20, 28)
    ]
    assert 0 < values[-1] < pr.price(o, 100, V)
    assert abs(values[1] - values[2]) < 2e-4
    inside = pr.price(
        replace(c, knock="in"), 100, V, barrier_modes=20, barrier_nodes=100
    )
    assert abs(inside + values[1] - pr.price(o, 100, V)) < 1e-12
    assert pr.price(replace(c, rebate=2), 115, V) == 2 * np.exp(-P.r * 0.15)
    b = DirichletLogBasis(-0.2, 0.2, 12, 80)
    assert np.allclose((b.B * b.w) @ b.B.T, np.eye(12), atol=1e-12)
    assert np.linalg.eigvalsh(b.D2)[-1] < 0


def test_multitime_option_contracts():
    pr = price_engine()
    o = Option(100, 0.10)
    assert abs(pr.price(ForwardStart(0, 0.10), 100, V) - pr.price(o, 100, V)) < 1e-11
    assert (
        abs(pr.price(GeometricAsian(100, (0.10,)), 100, V) - pr.price(o, 100, V))
        < 1e-12
    )
    assert pr.price(Chooser(100, 0.05, 0.10), 100, V) >= pr.price(o, 100, V)
    assert pr.price(Compound(o, 0.0, 2.0), 100, V) == max(
        pr.price(o, 100, V) - 2.0, 0.0
    )
    assert pr.price(Compound(o, 0.04, 2.0), 100, V) > 0
    assert pr.price(GeometricAsian(100, (0.03, 0.06, 0.10)), 100, V) > 0


def test_filter_smoothing_quote_operator_and_score():
    E = Engine(P, 3)
    f = DirectReturnFilter(E, log_modes=8, log_scale=12, jump_nodes=16)
    p = np.outer(*E.evaluation(V)).ravel(order="F")
    B, sh = quote_operator(E, lambda v: np.full(len(v), -2.0))
    assert np.allclose(B, np.eye(9), atol=1e-12) and sh == -2
    r = [0.01, -0.01]
    dt = 0.03
    res = f.smooth(r, dt, p, {0: (B, sh)})
    assert np.allclose(res.filtered[-1], res.smoothed[-1])
    assert np.allclose(res.filtered[:, 0], 1)
    assert abs(res.log_likelihood - f.run(r, dt, p)[1] + 2) < 1e-12
    d = np.eye(19)[18]
    score = direct_filter_score(f, r, dt, p, np.zeros_like(p), d)
    assert (
        abs(score.score - score.adjoint_score) < 1e-12
        and abs(score.posterior_tangent[0]) < 1e-12
    )
    x = natural_vector(P)
    h = 1e-5
    fn = lambda q: DirectReturnFilter(
        Engine(q, 3), log_modes=8, log_scale=12, jump_nodes=16
    ).run(r, dt, p)[1]
    fd = (fn(from_natural(P, x + h * d)) - fn(from_natural(P, x - h * d))) / (2 * h)
    assert abs(score.score - fd) < 2e-7


def test_stationary_direction_and_measure_basis_conversion():
    d = np.eye(19)[11]
    x = natural_vector(P)
    h = 1e-5
    for m in ("P", "Q"):
        _a, b = stationary_direction(P, 5, d, m)
        fd = (
            stationary(from_natural(P, x + h * d), 5, m)[0]
            - stationary(from_natural(P, x - h * d), 5, m)[0]
        ) / (2 * h)
        assert np.max(abs(b - fd)) < 2e-6
    E = Engine(P, 4)
    Q, _ = stationary_moments(E, "Q")
    assert abs(Q[0, 0] - 1) < 1e-12
    assert abs(E.bases[0].s * E.bases[0].J[:, 0] @ Q[:, 0] - P.factor1.theta_q) < 1e-12


def test_consistent_joint_likelihood_gradient():
    c = LinearPerpetual((0.001, 0.08, -0.04))
    q = Quote(c, 100, V, c.funding_rate(P, V), 0.02, "funding")
    data = MarketData((0.01, -0.01), (0.03, 0.03), V, (), {1: (q,)})
    cal = JointCalibration(
        P,
        data,
        n=3,
        pricing_settings=CFG,
        filter_settings={"log_modes": 7, "log_scale": 12, "jump_nodes": 12},
    )
    val = cal.evaluate()
    assert np.isfinite(val.loss) and val.history.smoothed_means.shape == (3, 2)
    free = ["m", "log_kappa_q1"]
    _, _, g = cal.local_jacobian(P, free=free)
    chart = cal.chart
    x = chart.encode(P)
    h = 1e-4
    for i, name in enumerate(free):
        d = np.eye(len(x))[chart.names.index(name)]
        fd = (
            cal.evaluate(chart.decode(x + h * d)).loss
            - cal.evaluate(chart.decode(x - h * d)).loss
        ) / (2 * h)
        assert abs(g[i] - fd) < 1e-4


def test_actual_joint_calibration_and_basis_recovery():
    pr = price_engine()
    o = Option(100, 0.1)
    perp = LinearPerpetual((0.002, 0.08, -0.04))
    q = [
        Quote(o, 100, V, pr.price(o, 100, V), 0.02),
        Quote(perp, 100, V, perp.funding_rate(P, V), 0.002, "funding"),
    ]
    start = replace(P, factor1=replace(P.factor1, kappa_q=3.4), lambda_q=0.7)
    cal = JointCalibration(
        start, MarketData(quotes=tuple(q)), n=3, pricing_settings=CFG
    )
    result = cal.fit(
        ["log_kappa_q1", "log_lambda_q"],
        bounds=[(np.log(2), np.log(6)), (np.log(0.3), np.log(1.5))],
        maxiter=18,
    )
    assert (
        result.success
        and result.objective < 1e-12
        and abs(result.parameters.lambda_q - P.lambda_q) < 1e-4
        and result.information_rank == 2
    )
    qs = []
    for v in [(0.02, 0.01), (0.06, 0.015), (0.03, 0.045)]:
        qs.extend(
            [
                Quote(perp, 100, v, perp.mark(100, v), 0.01, "price", "venue"),
                Quote(perp, 100, v, perp.funding_rate(P, v), 0.002, "funding", "venue"),
            ]
        )
    data = MarketData(quotes=tuple(qs))
    cal = JointCalibration(P, data, n=3, pricing_settings=CFG)
    fit = fit_model_and_basis(cal, {"venue": LinearPerpetual()}, maxiter=20)
    assert fit.success and np.allclose(
        fit.contracts["venue"].basis, perp.basis, atol=1e-6
    )


def test_periodic_funding_and_inverse_local_limit():
    E = Engine(P, 4)
    v = V
    S = 100.0
    for c in (LinearPerpetual(), AnchoredInversePerpetual()):
        r = PeriodicFunding(c, 0.01).fair_rate(E, S, v)
        assert abs(r - 0.03) < 1e-5
    c = AnchoredInversePerpetual((0.002, 0.1, -0.1))
    r = PeriodicFunding(c, 1e-5).fair_rate(E, S, v)
    assert abs(r - c.funding_rate(P, v)) < 1e-4
    assert abs(c.gain(100, 125) - 0.002) < 1e-12


def test_cached_vector_evaluation():
    E = Engine(P, 4)
    A = Arguments(z=4j, omega=0.5)
    vs = np.array([V, (0.03, 0.02), (0.02, 0.04)])
    out = E.conditional_values(A, 0.04, vs)
    assert np.allclose(out, [E.evaluate(A, 0.04, v).value for v in vs])
    pr = price_engine()
    ss = np.array([95, 100, 105])
    for c, q in [
        (Option(100, 0.12), "price"),
        (Option(100, 0.12, "put"), "price"),
        (VarianceSwap(0.12), "variance"),
        (LinearPerpetual((0.001, 0.08, -0.04)), "funding"),
    ]:
        assert np.allclose(
            pr.batch(c, ss, vs, q), [pr.price(c, s, v, q) for s, v in zip(ss, vs)]
        )


def test_finite_reduction_bound_and_fallback():
    X = np.zeros((2, 2, 3))
    X[0, 0, 0] = 1
    G = Tensor3(X.shape, [(1.0, (np.eye(2), np.eye(2), np.eye(3)))])
    model = CertifiedTucker(G, [X], [(1, 1, 1)])
    r = model.propagate(X, 0.2)
    assert r.rank == (1, 1, 1) and np.allclose(r.coefficients, np.exp(0.2) * X)
    Y = X.copy()
    Y[1, 1, 1] = 1.0
    r = model.propagate(Y, 0.2, tolerance=1e-8)
    assert r.rank is None and np.allclose(r.coefficients, np.exp(0.2) * Y)


def test_adaptive_and_information_diagnostics():
    a = AdaptiveEngine(
        P,
        atol=1e-5,
        cutoffs=(3, 4, 5),
        log_modes=(6, 8, 10),
        density_nodes=12,
        quad_nodes=48,
        jump_nodes=12,
    )
    r = a.transform(Arguments(z=1, omega=1), 0.04, V)
    assert r.status == "REFINEMENT_TOLERANCE_MET"
    J = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    c = np.eye(3)
    inf = information(J, c, targets=[1])
    assert inf.rank == 2 and inf.profiled.shape == (1, 1)
    des = select_observations(J, c, 2)
    assert len(des["indices"]) == 2 and des["information"].rank == 2
    b = radial_fourier_bound(P, 8.0, 0.04, V)
    assert abs(Engine(P, 4).evaluate(Arguments(z=8j), 0.04, V).value) <= b + 1e-6


def test_portfolio_workflow_and_transaction_costs():
    pr = price_engine()
    port = Portfolio(
        [
            Holding(Stock(), 0.1, "stock", 0.01, 1),
            Holding(Option(100, 0.10), 0.0, "call", 0.01, 2),
            Holding(LinearPerpetual(), 0.0, "perp", 0.01, 10),
            Holding(AnchoredInversePerpetual(), 0.0, "inverse", 0.001, 1),
        ]
    )
    sc = port.scenarios(pr, 100, V, 0.01, paths=96, steps=16, seed=7)
    assert sc.gains.shape == (96, 4)
    assert np.linalg.eigvalsh(sc.covariance)[0] >= -1e-10
    r = port.optimize(
        sc, risk_aversion=0.2, bounds=[(-1, 1)] * 4, gross_limit=1.5, margin_budget=8.0
    )
    assert (
        r.success and np.sum(abs(r.positions)) <= 1.500001 and r.margin_used <= 8.000001
    )
    assert port.evaluate_risk(sc)["variance"] >= 0 and r.transaction_cost >= 0


def test_general_event_claim_cash_and_exercise():
    pr = price_engine()
    c = BoundedClaim(
        0.10,
        100,
        lambda a, b, x: 2.0,
        2.0,
        2.0,
        (CashFlow(0.04, lambda a, b, x: 1.0, 1.0, 1.0),),
    )
    assert (
        abs(pr.price(c, 100, V) - (2 * np.exp(-P.r * 0.10) + np.exp(-P.r * 0.04)))
        < 1e-12
    )
    c = BoundedClaim(
        0.10,
        100,
        lambda a, b, x: 1.0,
        1.0,
        1.0,
        (ExerciseEvent(0.04, lambda a, b, x: 2.0, 2.0, 2.0),),
    )
    assert abs(pr.price(c, 100, V) - 2 * np.exp(-P.r * 0.04)) < 1e-12


def test_shared_pricing_adjoint():
    pr = price_engine()
    o = [Option(95, 0.08), Option(105, 0.08)]
    q = [(c, 100, V) for c in o]
    w = np.array([0.5, -0.25])
    dirs = np.eye(19)[[2, 4, 15]]
    a = european_adjoint(pr.options, q, w, dirs, time_nodes=17)
    expected = np.array(
        [
            sum(
                wt * direct_sensitivity(pr.options, c, 100, V, d).derivative
                for wt, c in zip(w, o)
            )
            for d in dirs
        ]
    )
    assert a.groups == 1 and np.max(abs(a.gradient - expected)) < 2e-5
