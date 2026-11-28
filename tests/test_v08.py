from dataclasses import replace

import numpy as np
import pytest

from joint_heston import *
from joint_heston.differentiation.structural import from_natural, natural_vector
from joint_heston.observations.cell_jets import FixedCellJet

P = benchmark()
V = (0.028, 0.018)
X = natural_vector(P)
SET = {"log_modes": 8, "log_scale": 8, "quad_nodes": 48, "jump_nodes": 16}


def pr(P=P, n=3):
    return PricingEngine(Engine(P, n), **SET)


def test_funding_contraction_and_implicit_rule_derivatives():
    E = Engine(P, 8)
    rule = BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2)
    kw = {"counts": (3, 3), "repair_tolerance": 0.1, "tolerance": 1e-11}
    r = solve_funding_rule(E, rule, **kw)
    C = certify_funding(r)
    assert (
        C.invariant and C.unclipped and C.contraction < 1 and C.log_error_bound < 1e-8
    )
    d, e = np.eye(5)[[0, 4]]
    a = funding_rule_second(r, d, e)
    h = 1e-5
    r1 = solve_funding_rule(E, replace(rule, slope=rule.slope + h), **kw)
    r0 = solve_funding_rule(E, replace(rule, slope=rule.slope - h), **kw)
    np.testing.assert_allclose(a.first_y, (r1.basis - r0.basis) / (2 * h), atol=2e-7)
    np.testing.assert_allclose(
        a.mixed,
        (funding_rule_second(r1, d).first_x - funding_rule_second(r0, d).first_x)
        / (2 * h),
        atol=2e-5,
    )
    un = solve_funding_rule(
        E,
        replace(
            rule, slope=0.0, intercept=(np.expm1((P.r - P.q) * rule.interval), 0, 0, 0)
        ),
        **kw,
        max_iterations=10,
    )
    assert certify_funding(un).status == "CONTRACTION_UNVERIFIED"


@pytest.mark.parametrize(
    "settlement,notional",
    [("linear", "start"), ("linear", "end"), ("inverse", "start"), ("inverse", "end")],
)
def test_funding_certificate_all_conventions(settlement, notional):
    E = Engine(P, 8)
    dt = 0.025
    carry = np.exp((P.r - P.q) * dt)
    r0 = (
        carry - 1
        if (settlement, notional) in [("linear", "start"), ("inverse", "end")]
        else 1 - 1 / carry
    )
    rule = BasisFundingRule(
        dt, (r0, 0, 0, 0), 0.2, settlement=settlement, notional_at=notional
    )
    r = solve_funding_rule(
        E, rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-10
    )
    C = certify_funding(r)
    assert C.invariant and C.log_error_bound < 1e-8


def test_feedback_structural_derivative_matches_mark():
    c = FeedbackPerpetual(
        BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2),
        counts=(3, 3),
        repair_tolerance=0.1,
        tolerance=1e-10,
    )
    d, e = np.eye(19)[[1, 2]]
    p = pr(n=8)
    r = p.structural_second(c, 100, V, d, e)
    assert r.value == p.price(c, 100, V)
    h = 1e-6
    fd = (
        pr(from_natural(P, X + h * e), 8).price(c, 100, V)
        - pr(from_natural(P, X - h * e), 8).price(c, 100, V)
    ) / (2 * h)
    assert abs(fd - r.first_y) < 2e-6


def test_fixed_and_moving_cell_likelihood():
    settings = {
        "counts": (3, 3),
        "log_modes": 8,
        "log_scale": 12,
        "jump_nodes": 16,
        "return_points": 41,
        "max_predictive_repair": 2,
        "max_conditioned_repair": 2,
    }
    E = Engine(P, 3)
    F = CellLaguerreFilter(E, **settings)
    d, e = np.eye(19)[[1, 2]]
    h = 1e-6
    for moving in (False, True):
        kw = settings if moving else settings | {"cell_edges": F.cell_edges}
        F1 = CellLaguerreFilter(E, **kw)
        J = CellFilterJet(F1, d, e)
        q = J.run([0.01, -0.02], 0.025, J.initial(V))
        assert q.maximum_base_difference < 1e-10

        def obj(P, kw=kw):
            f = CellLaguerreFilter(Engine(P, 3), **kw)
            return f.run([0.01, -0.02], 0.025, f.initial(V)).log_likelihood

        fd = (obj(from_natural(P, X + h * e)) - obj(from_natural(P, X - h * e))) / (
            2 * h
        )
        assert abs(q.log_likelihood.a[1] - fd) < 1e-5
    with pytest.raises(ValueError):
        FixedCellJet(F, d)


def test_positive_grid_joint_gradient_hessian():
    settings = {
        "variance_nodes": ([0.002, 0.02, 0.05, 0.15], [0.002, 0.015, 0.04, 0.12]),
        "return_points": 41,
        "return_extent": 0.6,
        "shock_nodes": 3,
        "max_mass_loss": 0.2,
        "max_predictive_exit": 1,
        "max_conditioned_exit": 1,
        "max_predictive_loss": 1,
        "scheme": "implicit_sqrt",
        "substeps": 2,
    }
    F = GuardedGridFilter(Engine(P, 3), **settings)
    d, e = np.eye(19)[[1, 11]]
    J = FixedGridJet(F, d, e)
    q = J.run([0.01, -0.02], 0.025, F.initial(V))
    assert q.maximum_base_difference < 1e-10

    def fdparam(P):
        f = GuardedGridFilter(Engine(P, 3), **settings)
        return f.run([0.01, -0.02], 0.025, f.initial(V)).log_likelihood

    h = 1e-5
    assert (
        abs(
            q.log_likelihood.a[1]
            - (
                fdparam(from_natural(P, X + h * e))
                - fdparam(from_natural(P, X - h * e))
            )
            / (2 * h)
        )
        < 1e-7
    )
    Q = Quote(LinearPerpetual((0.001, 0.08, -0.04)), 100, V, 0.04, 0.1, "funding")
    data = MarketData(
        returns=(0.01, -0.02),
        durations=(0.025, 0.025),
        initial_variance=V,
        concurrent_quotes={0: (Q,)},
    )
    cal = JointCalibration(
        P,
        data,
        n=3,
        filter_method="guarded_grid",
        filter_settings=settings,
        pricing_settings=SET,
    )
    names = ("log_lambda_p",)
    g = cal.curvature(free=names, method="analytic")
    x = cal.chart.encode(P)
    dx = np.eye(len(x))[cal.chart.names.index(names[0])] * 1e-4
    plus = cal.chart.decode(x + dx)
    minus = cal.chart.decode(x - dx)
    base = cal.evaluate(P).loss
    assert (
        abs(g.gradient[0] - (cal.evaluate(plus).loss - cal.evaluate(minus).loss) / 2e-4)
        < 1e-7
    )
    assert (
        abs(
            g.matrix[0, 0]
            - (cal.evaluate(plus).loss + cal.evaluate(minus).loss - 2 * base) / 1e-8
        )
        < 1e-5
    )


def test_marginal_cell_probability_and_guard():
    settings = {
        "counts": (3, 3),
        "log_modes": 8,
        "log_scale": 12,
        "jump_nodes": 16,
        "return_points": 41,
        "max_predictive_repair": 2,
        "max_conditioned_repair": 2,
    }
    F = MarginalCellLaguerreFilter(Engine(P, 3), **settings)
    K, _D, T = F.kernel(0.025)
    assert K.min() >= 0
    np.testing.assert_allclose(T.sum(1), 1, atol=1e-10)
    m = F.marginal_diagnostics[0.025]
    assert m.maximum_cir_marginal_error < 1e-9
    for j in range(2):
        C = cir_cell_transition(
            P.factors[j], F.engine.bases[j], F.cell_edges[j], 0.025, nodes=96
        )
        A = T.reshape(9, 3, 3).sum(axis=1 if j == 0 else 2)
        np.testing.assert_allclose(
            A, C[np.arange(9) % 3 if j == 0 else np.arange(9) // 3], atol=2e-10
        )
    H = F.run([0.01], 0.025, F.initial(V))
    assert H.status == "MARGINAL_CELL_REPAIR_BUDGET_MET"
    F.max_predictive_repair = 0
    with pytest.raises(FilterAccuracyError):
        F.run([0.01], 0.025, F.initial(V))


@pytest.mark.parametrize(
    "contract,kw",
    [
        (Barrier(Option(100, 0.06, "put"), (0.03, 0.06), lower=90, rebate=1), {}),
        (DiscreteLookback(100, (0.03, 0.06), "put"), {"nodes": 4}),
        (
            ContinuousLookback(100, 0.06, "put"),
            {"nodes": 4, "barrier_modes": 8, "barrier_nodes": 32},
        ),
        (
            DiscreteVariance((0, 0.03, 0.06), 0.05, "call"),
            {"accumulator_nodes": 8, "return_nodes": 12},
        ),
    ],
)
def test_path_matched_curvature(contract, kw):
    p = pr()
    d, e = np.eye(19)[[17, 16]]
    r = p.structural_second(contract, 100, V, d, e, **kw)
    assert abs(r.value - p.price(contract, 100, V, **kw)) < 1e-9
    h = 1e-5
    pp = pr(from_natural(P, X + h * e))
    pm = pr(from_natural(P, X - h * e))
    assert (
        abs(
            r.first_y
            - (pp.price(contract, 100, V, **kw) - pm.price(contract, 100, V, **kw))
            / (2 * h)
        )
        < 1e-6
    )
    assert (
        abs(
            r.mixed
            - (
                pp.structural_sensitivity(contract, 100, V, d, **kw).derivative
                - pm.structural_sensitivity(contract, 100, V, d, **kw).derivative
            )
            / (2 * h)
        )
        < 2e-5
    )


def test_lifted_obstacle_and_tight_stopping_bracket():
    p = pr(n=2)
    c = American(100, 0.06, "put")
    r = solve_lifted_american(
        p, c, 100, V, steps=4, collocation_points=9, tolerance=1e-3, max_exchange=1
    )
    assert r.value == p.price(
        c,
        100,
        V,
        american_method="lifted",
        exercise_steps=4,
        collocation_points=9,
        obstacle_tolerance=1e-3,
        max_exchange=1,
    )
    assert np.isfinite(r.holdout_violation) and r.max_sample_violation < 0.0011
    kw = {"steps": 8, "counts": (5, 5), "log_points": 81, "log_extent": 0.8}
    a = positive_american(p, c, 100, V, **kw)
    b = positive_american(p, c, 100, V, exit_payoff=True, **kw)
    assert a.lower <= b.lower <= b.upper <= a.upper + 1e-10


def test_lattice_optimizer_exact_and_budgeted():
    legs = [
        MarginLeg(LinearPerpetual(), 0.0, "cash"),
        MarginLeg(LinearPerpetual(), 0.0, "cash"),
    ]
    marks = np.array(
        [[[100, 100], [110, 106]], [[100, 100], [85, 98]], [[100, 100], [120, 103]]]
    )
    wallet = [Wallet("cash", 100)]
    kw = {"max_liquidation": 1.0}
    r = optimize_cross_margin(
        legs,
        wallet,
        marks,
        [0, 0.1],
        {"cash": 1.0},
        [(-1, 1), (-1, 1)],
        [0.5, 0.5],
        max_evaluations=25,
        **kw,
    )
    assert r.status == "FINITE_LATTICE_OPTIMUM" and r.evaluations == 25
    assert r.best.positions == (0.0, 1.0)
    r = optimize_cross_margin(
        legs,
        wallet,
        marks,
        [0, 0.1],
        {"cash": 1.0},
        [(-1, 1), (-1, 1)],
        [0.1, 0.1],
        max_evaluations=12,
        **kw,
    )
    assert r.evaluations <= 12 and r.status == "BUDGETED_NONLINEAR_SEARCH"
