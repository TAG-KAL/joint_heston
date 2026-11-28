"""Shared return-specific contractions of analytical Taylor components."""

import numpy as np
import pytest

from examples.benchmark_performance_v09 import joint
from joint_heston import DirectReturnFilter, Engine, benchmark
from joint_heston.differentiation.real_jets import RealJet
from joint_heston.observations import scores

RETURNS = (0.01, -0.013, 0.01, 0.01, -0.013)
TIME = 0.025
D, E = np.eye(19)[[14, 16]]


def make_filter(method, budget=5000000):
    return DirectReturnFilter(
        Engine(benchmark(), (2, 3)),
        log_modes=4,
        observation_method=method,
        max_entries=budget,
    )


@pytest.mark.parametrize("strategy", ["compressed", "auto"])
def test_streamed_mixed_kernel_components_reuse_terminal_blocks(strategy, monkeypatch):
    # n=6, d=7. Reserve two observed matrices and a batch of two columns
    # for each of the four Taylor components.
    budget = 4 * (2 * 6**2 + 2 * 42)
    f = make_filter(strategy, budget)
    R = RealJet(f.generator, D, E)
    full = R.kernel(TIME)
    expected = [
        tuple(np.einsum("ikj,k->ij", a, f.log.values(-r)) for a in full.a)
        for r in RETURNS
    ]
    calls = []
    propagate = R._kernel_columns

    def tracked(seed, t):
        calls.append(seed.shape[1])
        return propagate(seed, t)

    monkeypatch.setattr(R, "_kernel_columns", tracked)

    def unavailable(*args):
        pytest.fail("Complete derivative kernel requested")

    monkeypatch.setattr(R, "kernel", unavailable)
    actual = list(R.observations(f, RETURNS, TIME))
    assert calls == [2, 2, 2]
    assert np.shares_memory(actual[0].a[3], actual[2].a[3])
    assert np.linalg.norm(expected[0][3]) > 1e-8
    for a, ref in zip(actual, expected):
        np.testing.assert_allclose(a.a, ref, atol=5e-12, rtol=2e-12)


def test_score_streams_both_components_and_falls_back_when_too_small(monkeypatch):
    f = make_filter("kernel")
    p = np.outer(*f.engine.evaluation((0.028, 0.018))).ravel(order="F")
    dp = np.linspace(0.0, 0.05, len(p))
    quote = {1: (np.diag(np.linspace(1.0, 0.9, len(p))), 0.1)}
    dquote = {1: np.diag(np.linspace(0.0, 0.1, len(p)))}

    def evaluate(filt):
        return scores.direct_filter_score(filt, RETURNS, TIME, p, dp, E, quote, dquote)

    expected = evaluate(f)
    calls = []
    evolve = scores._directional_exponential

    def tracked(g, dg, X, t, adjoint=False):
        calls.append((X.shape[1], adjoint))
        return evolve(g, dg, X, t, adjoint)

    monkeypatch.setattr(scores, "_directional_exponential", tracked)
    two_columns = 2 * (2 * 6**2 + 2 * 42)
    for budget in (two_columns, 2 * (2 * 6**2 + 42) - 1):
        reduced = make_filter("compressed", budget)
        calls.clear()
        result = evaluate(reduced)
        if budget == two_columns:
            assert calls == [(2, False)] * 3
        else:
            assert all(width == 1 for width, _ in calls) and any(
                adj for _, adj in calls
            )
        assert not reduced.cache
        for key in (
            "log_likelihood",
            "contributions",
            "score",
            "posterior",
            "posterior_tangent",
            "adjoint_score",
        ):
            np.testing.assert_allclose(
                getattr(result, key), getattr(expected, key), atol=6e-12, rtol=3e-12
            )


def test_component_storage_rejection_and_directed_fallback():
    # A single full kernel fits, but only twice that allocation fits a score.
    f = make_filter("kernel", 6 * 42)
    R = RealJet(f.generator, D, E)
    with pytest.raises(ValueError, match="storage budget"):
        list(R.observations(f, RETURNS, TIME))
    with pytest.raises(ValueError, match="storage budget"):
        scores.return_kernel_direction(f, E, TIME)
    reduced = make_filter("auto", 4 * (2 * 36 + 42) - 1)
    assert list(R.observations(reduced, RETURNS, TIME)) == [None] * len(RETURNS)


def test_retained_compressed_matrices_count_toward_next_duration():
    f = make_filter("auto", 4 * (36 + 42))
    R = RealJet(f.generator, D, E)
    matrices = list(R.observations(f, [0.01] * 4, [0.02, 0.03, 0.02, 0.03]))
    assert np.shares_memory(matrices[0].v, matrices[2].v)
    assert matrices[1] is None and matrices[3] is None


def test_compressed_joint_jacobian_and_hessian_use_streamed_observations(monkeypatch):
    cal = joint()
    names = ("log_lambda_p", "log_sigma_j")
    ref = cal.curvature(free=names)
    cal.filter_settings = dict(
        cal.filter_settings,
        observation_method="compressed",
        propagation="contour",
        max_entries=4 * (2 * 81 + 2 * 135),
    )

    def unavailable(*args):
        pytest.fail(
            "Streamed calibration unexpectedly requested a directed or full jet"
        )

    monkeypatch.setattr(RealJet, "observation_action", unavailable)
    monkeypatch.setattr(RealJet, "kernel", unavailable)
    np.testing.assert_allclose(
        cal.analytic_jacobian(free=names)[-1], ref.gradient, atol=2e-9, rtol=2e-11
    )
    mixed = cal.curvature(free=names)
    np.testing.assert_allclose(mixed.matrix, ref.matrix, atol=3e-9, rtol=2e-11)


def test_observation_cache_budget_across_filter_calls(monkeypatch):
    # Two full kernels fit. A reused duration stays in the cache and can also
    # serve a single observation in the next automatic plan.
    filt = make_filter("auto", 2 * 6 * 42)
    calls = []
    propagate = filt.generator.exponential

    def counted(seed, duration, **kwargs):
        calls.append(duration)
        return propagate(seed, duration, **kwargs)

    monkeypatch.setattr(filt.generator, "exponential", counted)
    first = filt.kernel(0.02)
    filt.kernel(0.03)
    prior = np.eye(filt.n)[0]
    expected = np.einsum("ikj,k,i->j", first, filt.log.values(-0.01), prior)
    result, evidence, _ = filt.run([0.01], [0.02], prior)
    np.testing.assert_allclose(result * np.exp(evidence), expected, atol=1e-12)
    filt.kernel(0.04)
    assert calls == [0.02, 0.03, 0.04]
    assert list(filt.cache) == [0.02, 0.04]
    assert sum(k.size for k in filt.cache.values()) <= filt.max_entries


def test_smoothing_and_reverse_score_release_full_kernel_contractions(monkeypatch):
    import weakref

    filt = DirectReturnFilter(Engine(benchmark(), 3), log_modes=5)
    returns = np.linspace(-0.01, 0.01, 30)
    prior = np.eye(filt.n)[0]
    plan = filt._component_observation_plan
    live = []
    calls = []

    def tracked(*args):
        at = plan(*args)

        def lookup(i):
            matrices = at(i)
            live[:] = [ref for ref in live if ref() is not None]
            # At most the previous step and current component tuple are live.
            assert len(live) <= len(matrices)
            live.extend(weakref.ref(m) for m in matrices)
            calls.append(i)
            return matrices

        return lookup

    monkeypatch.setattr(filt, "_component_observation_plan", tracked)
    history = filt.smooth(returns, TIME, prior)
    both_passes = list(range(len(returns))) + list(reversed(range(len(returns))))
    assert calls == both_passes
    calls.clear()

    # A single Taylor block produces both value and derivative kernels.
    def unnecessary(*args):
        pytest.fail("Value kernel propagated separately for a directional score")

    monkeypatch.setattr(filt, "kernel", unnecessary)
    score = scores.direct_filter_score(filt, returns, TIME, prior, 0 * prior, E)
    assert calls == both_passes
    np.testing.assert_allclose(score.log_likelihood, history.log_likelihood, atol=1e-11)
    np.testing.assert_allclose(score.score, score.adjoint_score, atol=1e-11)
