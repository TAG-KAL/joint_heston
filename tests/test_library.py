from dataclasses import replace

import numpy as np

from joint_heston import *
from joint_heston.constraints import diagnostics
from joint_heston.direct import Tensor3
from joint_heston.filtering import observation_matrix
from joint_heston.numerics import TuckerBasis, reduced_action, residual_norm
from joint_heston.observations import gaussian_quote_likelihood
from joint_heston.risk import gain_statistics, price_covariance

P = benchmark()
V = (0.028, 0.018)


def test_constraints_roundtrip():
    for strict in [False, True]:
        c = Coordinates(P, strict)
        q = c.decode(c.encode(P))
        assert np.allclose(P.C, q.C)
        assert np.allclose(P.arr("k"), q.arr("k"))
        assert diagnostics(q)["boundary_certified"]
        x = c.encode(P)
        x[8:14] = [0.2, -0.4, 0.1, 0.8, -0.6, 0.2]
        q = c.decode(x)
        assert np.linalg.eigvalsh(q.C)[0] > 0


def test_european_and_digital_decomposition():
    e = Engine(P, 4)
    pr = OptionPricer(e, log_modes=18, quad_nodes=100, jump_nodes=48)
    S = 100
    T = 0.15
    K = 100
    call = pr.price(Option(K, T), S, V)
    put = pr.price(Option(K, T, "put"), S, V)
    assert abs(call - put - (S * np.exp(-P.q * T) - K * np.exp(-P.r * T))) < 0.015
    digital = pr.price(Option(K, T, "call", "cash_digital"), S, V)
    asset = pr.price(Option(K, T, "call", "asset_digital"), S, V)
    assert 0 < digital < 1 and 0 < asset < S
    assert abs(call - (asset - K * digital)) < 0.04
    assert (
        abs(
            call
            - DirectEuropean(e, log_modes=18, log_scale=6, source_nodes=100)
            .price(S, K, T, V)
            .value
        )
        < 0.03
    )
    assert (
        pr.price(Option(95, 0), 100, V) == 5
        or abs(pr.price(Option(95, 0), 100, V) - 5) < 1e-12
    )


def test_exercise_and_barrier():
    pr = OptionPricer(Engine(P, 4), log_modes=16, quad_nodes=90)
    o = Option(100, 0.15, "put")
    e = pr.price(o, 100, V)
    a = pr.price(Option.american_grid(100, 0.15, "put", 4), 100, V)
    assert a >= e - 0.01
    for lo, hi in [(90, None), (None, 110), (90, 110)]:
        b = Barrier(o, (0.05, 0.1, 0.15), lo, hi)
        out = pr.price(b, 100, V)
        inn = pr.price(replace(b, knock="in"), 100, V)
        assert 0 <= out <= e and abs(out + inn - e) < 1e-12
    hit = Barrier(o, (0.0, 0.15), lower=101, rebate=2.0)
    assert abs(pr.price(hit, 100, V) - 2 * np.exp(-P.r * 0.15)) < 1e-12


def test_direct_filter_and_particle():
    e = Engine(P, 2)
    f = DirectReturnFilter(e, log_modes=24, log_scale=8)
    p0 = np.array([1, 0, 0, 0.0])
    r = 0.01
    t = 0.04
    A = f.observation(r, t)
    ref = observation_matrix(e, r, t, cutoff=160, nodes=100)
    assert abs(A[0, 0] - ref[0, 0]) < 0.5
    post, ll, _h = f.run([r, -0.02], t, p0)
    assert post[0] == 1 and np.isfinite(ll) and len(f.cache) == 1
    g = ParticleFilter(P, 256, 8, seed=2)
    result = g.run([r, -0.02], t, V)
    assert (
        np.isclose(result.weights.sum(), 1)
        and np.all(result.effective_sizes > 0)
        and np.isfinite(result.log_likelihood)
    )
    assert g.run([r, -0.02], t, V).log_likelihood == result.log_likelihood


def test_funding_and_path():
    e = Engine(P, 4)
    c = LinearPerpetual()
    assert abs(c.mark(100, V) - 100) < 1e-12
    t = 0.12
    carry = P.r - P.q
    target = 100 * np.expm1(carry * t)
    assert abs(expected_funding(e, c, 100, V, t, "Q") - target) < 1e-10
    assert abs(InversePerpetual(100).gain(100, 125) - 0.2) < 1e-12
    a = price_path(P, Asian(100, 0.1), 100, V, paths=256, steps=12)
    b = price_path(P, Lookback(100, 0.1), 100, V, paths=256, steps=12)
    assert a.value > 0 and b.value >= a.value and a.standard_error > 0


def test_tucker_and_risk():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3, 3, 5))
    G = Tensor3(X.shape, [(1, (np.eye(3), np.eye(3), np.eye(5)))])
    B = TuckerBasis([X], (2, 2, 3))
    Z = B.project(X)
    R = reduced_action(G, B)
    assert np.allclose(R.action(Z.ravel(order="F")), Z.ravel(order="F"))
    assert residual_norm(G, B, Z) < 1e-12
    C = price_covariance(P, V, np.eye(3))
    assert np.linalg.eigvalsh(C)[0] > 0
    assert gain_statistics([[1, 2], [-1, -2], [0, 1]], [1, 1])["variance"] > 0


def test_joint_fit_and_quote_callback():
    c = LinearPerpetual((0.001, 0.08, -0.04))
    q = Quote(c, 100, V, c.funding_rate(P, V), 0.001, "funding")
    obj = JointObjective([q], n=3)
    assert obj(P) < 1e-20
    start = replace(P, factor1=replace(P.factor1, kappa_q=3.3))
    fit, _sol = fit_joint(
        start, obj, ["log_kappa_q1"], [(np.log(2), np.log(6))], maxiter=12
    )
    assert abs(fit.factor1.kappa_q - 4) < 1e-4
    pr = OptionPricer(Engine(P, 2), log_modes=8, quad_nodes=32)
    callback = gaussian_quote_likelihood(pr, [q])
    x = callback(np.array([V, V]))
    assert np.isclose(x[0], x[1])
    assert np.isfinite(
        ParticleFilter(P, 64, 4).run([0.01], 0.02, V, {0: callback}).log_likelihood
    )


def test_reduced_propagation_and_surface_diagnostics():
    from joint_heston.numerics import call_surface_diagnostics, propagate_reduced

    X = np.zeros((2, 2, 3))
    X[0, 0, 0] = 1
    G = Tensor3(X.shape, [(1, (np.eye(2), np.eye(2), np.eye(3)))])
    B = TuckerBasis([X], (1, 1, 1))
    r = propagate_reduced(G, B, X, 0.2)
    assert (
        np.allclose(r.coefficients, np.exp(0.2) * X) and r.max_sampled_residual < 1e-12
    )
    k = [90, 100, 110]
    c = [12, 6, 3]
    assert call_surface_diagnostics(P, 100, 0.15, k, c)["passed"]
    assert not call_surface_diagnostics(P, 100, 0.15, k, [12, 6, 7])["passed"]


def test_rate_contracts_and_custom_payoff():
    p = OptionPricer(Engine(P, 2), log_modes=8, quad_nodes=48)
    x = p.bounded_european(lambda x: np.ones_like(x) * 2, 100, 100, 0.15, V, 2.0, 2.0)
    assert abs(x - 2 * np.exp(-P.r * 0.15)) < 1e-12
    f = Forward(0.2, 100)
    assert abs(f.value(P, 100)) > 0
    assert Futures(0.2).mark(P, 100) == f.fair_delivery(P, 100)
    b = barrier_grid(Option(100, 0.15), 4, upper=115)
    assert len(b.monitoring) == 5


def test_strike_cache_and_csv(tmp_path):
    from joint_heston.observations import read_option_quotes, read_returns

    pr = OptionPricer(Engine(P, 2), log_modes=8, quad_nodes=48)
    pr.surface([Option(90, 0.05), Option(100, 0.05), Option(110, 0.05)], 100, V)
    assert len(pr._cache) == 1
    f = tmp_path / "r.csv"
    f.write_text("return,duration\n.01,.004\n-.02,.004\n")
    r, t = read_returns(f)
    assert len(r) == 2 and t[0] == 0.004
    f = tmp_path / "o.csv"
    f.write_text(
        "spot,strike,maturity,kind,v1,v2,price,error_scale\n100,100,.15,call,.028,.018,3.86,.02\n"
    )
    assert len(read_option_quotes(f)) == 1
