"""Independent finite-matrix, quadrature and likelihood checks for Volume C.12."""

from math import factorial

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm, null_space
from scipy.special import eval_laguerre, poch, roots_laguerre, roots_legendre

from examples.benchmark_performance_v09 import PRICING, V, joint
from joint_heston import (
    Arguments,
    DirectEuropean,
    DirectReturnFilter,
    Engine,
    LogLaguerre,
    Option,
    PricingEngine,
    benchmark,
)
from joint_heston.analytical.mobius import (
    ReferenceError,
    endpoint_action,
    endpoint_factors,
)
from joint_heston.numerics.structured_exponential import contour_action, krylov_action
from joint_heston.pricing.realspace import RealGenerator
from joint_heston.spectral.log_algebra import gaussian_sequences


@pytest.mark.parametrize("m", [2, 12, 24, 96])
def test_log_coordinates_and_weak_stiffness(m):
    log = LogLaguerre(m, 8.0)
    normal = np.repeat([1.0, -1.0], m) / np.sqrt(2 * m)
    T = null_space(normal[None, :])
    D = -log.scale * (np.triu(np.ones((m, m)), 1) + np.eye(m) / 2)
    raw = np.kron(np.diag([1, -1]), D)
    dx = T.T @ raw @ T
    dxx = -(raw @ T).T @ (raw @ T)
    q = T.T @ raw.T @ normal
    np.testing.assert_allclose(log.T, T, atol=5e-15, rtol=2e-13)
    np.testing.assert_allclose(log.D1, dx, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(log.D2, dxx, atol=5e-12, rtol=2e-13)
    np.testing.assert_allclose(dx @ dx - np.outer(q, q), dxx, atol=8e-12, rtol=2e-13)
    U = log.from_modes(np.eye(log.dim))
    np.testing.assert_allclose(dx @ U, U * log.frequencies, atol=4e-13, rtol=2e-13)
    np.testing.assert_allclose(log.to_modes(q), log.boundary_modes, rtol=4e-14)
    np.testing.assert_allclose(
        np.vdot(q, q), log.scale**2 * (4 * m * m - 1) / 12, rtol=2e-13
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(-dxx),
        np.sort(log.weak_spectrum),
        atol=3e-15 * log.weak_spectrum.max(),
        rtol=2e-13,
    )


def test_cayley_modes_preserve_conjugacy_at_large_cutoffs():
    log = LogLaguerre(1024, 8.0)
    for pair in (log.frequencies, log.boundary_modes):
        np.testing.assert_array_equal(pair, pair[::-1].conj())
    # In raw coordinates the boundary vector follows two arithmetic sequences.
    # Their FFT gives an independent check at the two extremal frequencies.
    n = log.n
    raw = -log.scale * (np.arange(n) + 0.5) / np.sqrt(2 * n)
    expected = np.fft.fft(np.r_[raw, -raw[::-1]], norm="ortho")[1:]
    np.testing.assert_allclose(
        log.boundary_modes[[0, -1]], expected[[0, -1]], rtol=5e-15
    )


def test_translation_against_split_polynomial_quadrature_and_displacement():
    m, h = 12, 8.0
    log = LogLaguerre(m, h)
    t, w = roots_laguerre(m)
    j = np.arange(m)[:, None]
    x = np.random.default_rng(12).normal(size=(log.dim, 4))
    for y in (0.0, 0.21, -0.14):
        a = h * abs(y)
        same = (eval_laguerre(j, t) * w) @ eval_laguerre(j, t + a).T
        t0, w0 = roots_legendre(m)
        u = a * (1 + t0) / 2
        cross = (eval_laguerre(j, u) * (w0 * a / 2)) @ eval_laguerre(j, a - u).T
        raw = np.exp(-a / 2) * np.block([[same, 0 * same], [cross, same.T]])
        ref = log.T.T @ (raw.T if y < 0 else raw) @ log.T
        op = log.translation_operator(y)
        np.testing.assert_allclose(op.matrix, ref, atol=4e-14, rtol=2e-13)
        for method in ("dense", "fft", "auto"):
            np.testing.assert_allclose(
                op.apply(x, method), ref @ x, atol=1e-13, rtol=2e-13
            )
    for method in ("hermite", "real", "fft"):
        log = LogLaguerre(m, h, method)
        op = log.gaussian_operator(-0.05, 0.12, 24)
        q, r, c = op.displacement()
        np.testing.assert_allclose(
            log.D1 @ op.matrix - op.matrix @ log.D1,
            np.outer(q, r) + np.outer(c, q),
            atol=5e-13,
            rtol=2e-13,
        )
        U = log.from_modes(np.eye(log.dim))
        np.testing.assert_allclose(
            op.cayley_matrix(), U.conj().T @ op.matrix @ U, atol=5e-14, rtol=2e-13
        )


@pytest.mark.parametrize("mu,sigma,m", [(-0.05, 0.12, 12), (0.17, 0.037, 96)])
def test_integrated_jump_scores_against_adaptive_integral(mu, sigma, m):
    for sign in [1, -1]:
        mean = sign * mu

        def integrand(u, mean=mean, sign=sign):
            a = 8 * (mean + sigma * u)
            c = np.exp(-a / 2) * eval_laguerre(np.arange(2 * m), a)
            scores = np.array(
                [
                    1,
                    sign * u,
                    u * u - 1,
                    u * u - 1,
                    sign * (u**3 - 3 * u),
                    u**4 - 5 * u * u + 2,
                ]
            )
            return c[:, None] * scores * np.exp(-u * u / 2) / np.sqrt(2 * np.pi)

        ref = quad_vec(
            integrand, max(-mean / sigma, -18), 18, epsabs=1e-13, epsrel=1e-13
        )[0]
        for method in ("real", "fft"):
            pair = gaussian_sequences(m, 8.0, mu, sigma, method)
            actual = pair[int(sign < 0)] * np.array(
                [1, sigma, sigma, sigma**2, sigma**2, sigma**2]
            )
            np.testing.assert_allclose(actual, ref, atol=6e-13, rtol=2e-13)


@pytest.mark.parametrize(
    "measure,stock,rw",
    [("P", False, 1.0), ("Q", False, 1.0), ("Q", True, 1.0), ("P", False, 0.35)],
)
def test_canonical_and_shifted_actions(measure, stock, rw):
    E = Engine(benchmark(), 3)
    g = RealGenerator(E, LogLaguerre(7), measure, stock, 24, rw)
    G = g.canonical
    A = g.G.dense()
    B = np.random.default_rng(4).normal(size=(len(A), 3))
    z = 0.1 + 2j
    if rw == 1 and not stock:
        full = E.operators(Arguments(z=z, omega=int(measure == "Q")))[1][0].dense()
        jump = g.lam * np.expm1(g.mu * z + E.params.sigma_j**2 * z * z / 2)
        np.testing.assert_allclose(
            G.polynomial(z) + jump * np.eye(G.n), full, atol=3e-13, rtol=2e-13
        )
    for adj, ref in [(False, A), (True, A.T)]:
        np.testing.assert_allclose(G.action(B, adj), ref @ B, atol=1e-12, rtol=2e-13)
        np.testing.assert_allclose(
            g.raw_action(B, adj), ref @ B, atol=1e-12, rtol=2e-13
        )
        R = G.shifted(z, 0.034, adj)
        assert R is G.shifted(z, 0.034, adj)
        x = R.solve(B + 1j * B / 3)
        np.testing.assert_allclose(
            z * x - 0.034 * ref @ x, B + 1j * B / 3, atol=7e-13, rtol=2e-13
        )
        result, report = contour_action(G, 0.034, B[None], adjoint=adj)
        target = expm(0.034 * ref) @ B
        np.testing.assert_allclose(result[0], target, atol=5e-12, rtol=2e-13)
        assert report.beta < report.alpha and report.half_intervals >= 16
    with pytest.raises(ArithmeticError):
        contour_action(G, 0.034, B[None], max_intervals=8)


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("z", [0, 8j, 20j])
def test_mobius_factors_against_volume_iv_coefficients(n, z):
    f = benchmark().factor1
    t = 0.05
    b = f.eta * z - f.kappa_p
    c = z * (z - 1) / 2
    L, d, R, _ = endpoint_factors(f, b, c, t, n)
    (A, B), (C, F) = expm(t * np.array([[b, c], [-f.alpha, 0.0]]))
    den = F - f.s * B
    P = 1 + (C - f.s * A) / (f.s * den)
    Q = f.s * B / den
    Z = (A + f.s * B) / den
    expected = np.empty((n, n), complex)
    for i, j in np.ndindex(n, n):
        expected[i, j] = np.sqrt(
            factorial(i) * factorial(j) / (poch(f.k, i) * poch(f.k, j))
        ) * sum(
            poch(f.k, i + j - l)
            * (-P) ** (i - l)
            * Q ** (j - l)
            * Z**l
            / (factorial(i - l) * factorial(j - l) * factorial(l))
            for l in range(min(i, j) + 1)
        )
    np.testing.assert_allclose((L * d) @ R.T, expected, atol=1e-14, rtol=2e-13)


def test_mobius_endpoint_reference_and_finite_leakage():
    g = RealGenerator(Engine(benchmark(), 5), LogLaguerre(7), "P")
    z, t = 8j, 0.05
    X = np.random.default_rng(4).normal(size=(5, 5))
    ref, leak, corr = g.canonical.endpoint_completion(z, t, X)
    assert np.linalg.norm(leak) > 1e-8
    finite = expm(t * g.canonical.polynomial(z)) @ X.ravel(order="F")
    np.testing.assert_allclose(
        (ref + leak + corr).ravel(order="F"), finite, atol=3e-13, rtol=2e-13
    )


def test_scaled_endpoint_action_at_large_cutoff_against_generating_function():
    n, z, t = 1280, 200j, 0.25
    f = benchmark().factor1
    b, c = f.eta * z - f.kappa_p, z * (z - 1) / 2
    m = np.array([[b, c], [-f.alpha, 0.0]])
    flows = expm(np.linspace(0, t, 65)[:, None, None] * m)
    den = flows[:, 1, 1] - f.s * flows[:, 0, 1]
    phase = np.unwrap(np.angle(den))
    scalar = np.exp(-f.k * (np.log(abs(den[-1])) + 1j * phase[-1]))
    (A, B), (C, _) = flows[-1]
    P = 1 + (C - f.s * A) / (f.s * den[-1])
    Q = f.s * B / den[-1]
    Z = (A + f.s * B) / den[-1]

    # Specialize IV.6.1 at a fixed end-mode variable u and extract every
    # start-mode coefficient. For this terminal, the omitted tail is < 1e-300.
    u = 0.43 + 0.06j
    j = np.arange(n)
    norms = np.r_[1.0, np.cumprod(np.sqrt((f.k + j[:-1]) / (1 + j[:-1])))]
    terminal = norms * u**j
    reference = scalar * norms / (1 + P * u) ** f.k * ((Q + Z * u) / (1 + P * u)) ** j
    with np.errstate(over="raise", invalid="raise"):
        actual = endpoint_action(f, b, c, t, terminal)
    assert np.linalg.norm(actual - reference) < 3e-13 * np.linalg.norm(reference)
    with pytest.raises(ReferenceError, match="Unscaled endpoint"):
        endpoint_factors(f, b, c, t, n)

    # The stationary zero-frequency action is diagonal even after elapsed
    # times where the unscaled scalar Möbius propagator would overflow.
    t = 1000.0
    diagonal = np.exp(-t * f.kappa_p * j)
    np.testing.assert_array_equal(
        endpoint_action(f, -f.kappa_p, 0.0, t, terminal), diagonal * terminal
    )


def test_guarded_contour_krylov_and_raw_affine_pricing():
    E = Engine(benchmark(), 3)
    option = Option(96, 0.06, "call")
    ref = PricingEngine(E, **PRICING).price(option, 100, V)
    for method in ("contour", "raw", "krylov", "auto"):
        result = PricingEngine(E, **PRICING, propagation=method).price(option, 100, V)
        np.testing.assert_allclose(result, ref, atol=5e-10, rtol=1e-11)


def test_observation_strategies_smoothing_and_storage_guard():
    E = Engine(benchmark(), 3)
    kw = {"log_modes": 7, "jump_nodes": 20}
    f = DirectReturnFilter(E, **kw)
    p = np.kron(*E.evaluation(V)[::-1])
    r = np.array([0.015, -0.01, 0.015, 0.01])
    dt = np.array([0.02, 0.03, 0.02, 0.04])
    update = np.diag(np.linspace(1, 0.8, 9))
    updates = {1: (update, 0.125)}
    ref = f.smooth(r, dt, p, updates)
    for method in ("auto", "directed", "compressed"):
        limited = DirectReturnFilter(
            E, **kw, max_entries=260, observation_method=method
        )
        h = limited.smooth(r, dt, p, updates)
        for key in ("log_evidence", "filtered", "smoothed"):
            np.testing.assert_allclose(
                getattr(h, key), getattr(ref, key), atol=3e-12, rtol=2e-13
            )
        assert not limited.cache
        with pytest.raises(ValueError, match="storage"):
            limited.kernel(dt[0])
        np.testing.assert_allclose(
            limited.observation(r[0], dt[0]),
            f.observation(r[0], dt[0]),
            atol=4e-12,
            rtol=2e-13,
        )


@pytest.mark.parametrize("observation_method", ["kernel", "directed"])
def test_shared_resolvent_calibration_derivatives(observation_method):
    cal = joint()
    cal.pricing_settings = dict(cal.pricing_settings)
    cal.filter_settings = dict(cal.filter_settings)
    params = ("log_lambda_q", "log_sigma_j")
    for settings in (cal.pricing_settings, cal.filter_settings):
        settings.update(jump_method="real")
    cal.filter_settings["observation_method"] = observation_method
    ref = cal.curvature(free=params)
    for settings in (cal.pricing_settings, cal.filter_settings):
        settings.update(propagation="contour")
    jac = cal.analytic_jacobian(free=params)[-1]
    out = cal.curvature(free=params)
    np.testing.assert_allclose(jac, ref.gradient, atol=3e-9, rtol=2e-13)
    np.testing.assert_allclose(out.matrix, ref.matrix, atol=5e-9, rtol=2e-13)


def test_contour_affine_source_and_scale_separated_columns():
    g = RealGenerator(Engine(benchmark(), 2), LogLaguerre(4), "P")
    rng = np.random.default_rng(801)
    t, n = 0.04, g.G.size
    seed = rng.normal(size=(n, 2)) * [1, 1e-9]
    forcing = rng.normal(size=(n, 2)) * [1, 1e-9]
    augmented = np.zeros((n + 2, n + 2))
    augmented[:n, :n] = g.G.dense().T
    augmented[:n, n:] = forcing
    reference = (expm(t * augmented) @ np.vstack([seed, np.eye(2)]))[:n]
    for rule in ("nested", "adaptive"):
        value, report = contour_action(
            g.canonical, t, seed[None], sources=forcing[None], adjoint=True, rule=rule
        )
        np.testing.assert_allclose(
            value[0] * [1, 1e9], reference * [1, 1e9], rtol=2e-11, atol=1e-11
        )
        assert report.rule == rule
    # Complex forcing on its own requires complex arithmetic in the augmented basis.
    homogeneous = expm(t * augmented[:n, :n]) @ seed
    expected = homogeneous + 1j * (reference - homogeneous)
    result = krylov_action(
        g.canonical, t, seed, source=1j * forcing, adjoint=True, atol=1e-20
    )
    np.testing.assert_allclose(
        result * [1, 1e9], expected * [1, 1e9], rtol=2e-10, atol=2e-11
    )


def test_structured_backend_at_public_pricing_entry_points():
    E = Engine(benchmark(), 3)
    solvers = [
        DirectEuropean(E, log_modes=7, jump_method="real", propagation=method)
        for method in ("taylor", "contour")
    ]
    values = [s.price(100, 96, 0.06, V).value for s in solvers]
    assert solvers[1].generator.last_contour is not None
    np.testing.assert_allclose(values[1], values[0], rtol=4e-12)
    option = Option(104, 0.06)
    direction = np.eye(19)[15]
    pricers = [
        PricingEngine(E, **PRICING, propagation=method, jump_method="real")
        for method in ("taylor", "contour")
    ]
    sensitivities = [
        pr.structural_sensitivity(option, 100, V, direction) for pr in pricers
    ]
    np.testing.assert_allclose(
        sensitivities[0].derivative, sensitivities[1].derivative, rtol=1e-10, atol=1e-12
    )


def test_auto_falls_back_if_contour_enclosure_fails(monkeypatch):
    g = RealGenerator(Engine(benchmark(), 4), LogLaguerre(13), "P", propagation="auto")
    rhs = np.random.default_rng(65).normal(size=(g.G.size, 2))
    assert g.use_contour(2)
    monkeypatch.setattr(g.canonical, "enclosure", lambda time, alpha: alpha)
    actual = g.exponential(rhs, 0.02)
    assert g.last_contour is None
    g.propagation = "taylor"
    np.testing.assert_allclose(actual, g.exponential(rhs, 0.02), rtol=4e-13, atol=1e-13)
    g.propagation = "contour"
    with pytest.raises(ArithmeticError, match="enclosure"):
        g.exponential(rhs, 0.02)


def test_broad_gaussian_resolves_high_order_laguerre_coefficients():
    m, h, sigma = 96, 8.0, 1e6
    modes = np.arange(2 * m)

    def integrand(x):
        density = np.exp(-0.5 * (x / (h * sigma)) ** 2) / (
            h * sigma * np.sqrt(2 * np.pi)
        )
        return np.exp(-x / 2) * eval_laguerre(modes, x) * density

    # Resolve the Laguerre functions in their own coordinates. At x=1100
    # the last retained order is already in its exponentially small tail.
    reference = quad_vec(integrand, 0.0, 1100.0, epsabs=1e-18, epsrel=1e-13)[0]
    plus, minus = gaussian_sequences(m, h, 0.0, sigma, "real")
    for half in (plus, minus):
        np.testing.assert_allclose(half[:, 0], reference, atol=5e-18, rtol=5e-12)


def test_narrow_gaussian_scores_away_from_and_at_continuity_boundary():
    m, h, sigma = 96, 8.0, 1e-11
    mu, a = 0.1, h / 2
    # At this distance the omitted half lies over 10^9 standard deviations away.
    c0 = np.exp(-a * mu + 0.5 * (a * sigma) ** 2)
    reference = c0 * np.array(
        [1, -a, sigma * a * a, a * a, -sigma * a**3, a * a + sigma**2 * a**4]
    )
    plus, minus = gaussian_sequences(m, h, mu, sigma, "real")
    np.testing.assert_allclose(plus[0], reference, atol=1e-22, rtol=3e-13)
    np.testing.assert_array_equal(minus, 0)

    # At the origin c0 equals erfcx(a*sigma/sqrt(2))/2. Its second
    # sigma derivative stays finite while the two raw score terms diverge.
    from scipy.special import erfcx

    u = a * sigma / np.sqrt(2.0)
    hessian = 0.5 * a * a * ((1 + 2 * u * u) * erfcx(u) - 2 * u / np.sqrt(np.pi))
    for method in ("real", "fft"):
        plus, minus = gaussian_sequences(m, h, 0.0, sigma, method)
        for half in (plus, minus):
            np.testing.assert_allclose(half[0, 5], hessian, rtol=3e-13)


@pytest.mark.parametrize("method", ["contour", "raw"])
def test_structured_propagation_without_native_log_matrices(monkeypatch, method):
    from joint_heston.pricing.realspace import EventSolver
    from joint_heston.spectral.log_algebra import LaguerreTranslation

    engine = Engine(benchmark(), 2)
    t = 0.03

    def actions(backend):
        settings = {"log_modes": 5, "propagation": backend}
        event = EventSolver(engine, **settings)
        state = event.terminal(lambda x: (x < 0).astype(float), 1.0, 0.0)
        european = DirectEuropean(engine, **settings)
        filt = DirectReturnFilter(engine, **settings)
        return (
            event.propagate(state, t).coefficients,
            event.propagate_many([state, state], t)[1].coefficients,
            european.propagate(t),
            filt.kernel(t),
            filt.observation_action(0.02, t, np.ones(filt.n)),
        )

    expected = actions("taylor")

    def unavailable(self):
        pytest.fail("Unexpected native log matrix or tensor construction")

    for cls, attr in (
        (LogLaguerre, "D1"),
        (LogLaguerre, "D2"),
        (RealGenerator, "_native_tensor"),
        (LaguerreTranslation, "matrix"),
    ):
        monkeypatch.setattr(cls, attr, property(unavailable))
    # At moderate cutoffs the raw backend ordinarily benchmarks both dense
    # BLAS and convolution. Exercise its convolution-only memory path here.
    monkeypatch.setattr(LaguerreTranslation, "apply", LaguerreTranslation._fft_action)
    for actual, reference in zip(actions(method), expected):
        np.testing.assert_allclose(actual, reference, atol=5e-12, rtol=2e-12)


def test_auto_uses_raw_fft_for_large_log_cutoff(monkeypatch):
    from joint_heston.spectral.log_algebra import LaguerreTranslation

    g = RealGenerator(
        Engine(benchmark(), 2), LogLaguerre(1025), "P", propagation="auto"
    )
    assert not g.use_contour(2)

    def unavailable(self):
        pytest.fail("Dense log data exceeds the automatic memory budget")

    for cls, attr in (
        (RealGenerator, "_native_tensor"),
        (RealGenerator, "canonical"),
        (LaguerreTranslation, "matrix"),
    ):
        monkeypatch.setattr(cls, attr, property(unavailable))
    B = np.random.default_rng(33).normal(size=(g.size, 2))
    actual = g.exponential(B, 1e-7)
    g.propagation = "raw"
    np.testing.assert_allclose(actual, g.exponential(B, 1e-7), rtol=3e-13, atol=1e-13)


def test_endpoint_action_streams_complex_batches_and_preserves_completion():
    engine = Engine(benchmark(), 5)
    g = RealGenerator(engine, LogLaguerre(6), "P").canonical
    rng = np.random.default_rng(320)
    X = rng.normal(size=(5, 5, 3)) + 1j * rng.normal(size=(5, 5, 3))
    for z in (0, 8j, 20j):
        time = 0.08
        f = engine.params.factor1
        b, c = f.eta * z - f.kappa_p, z * (z - 1) / 2
        L, d, R, scalar = endpoint_factors(f, b, c, time, 5)
        expected = scalar * ((L * d) @ R.T).T @ X.reshape(5, -1)
        np.testing.assert_allclose(
            endpoint_action(f, b, c, time, X).reshape(5, -1),
            expected,
            rtol=4e-14,
            atol=2e-14,
        )
        reference, leakage, response = g.endpoint_completion(z, time, X)
        for i in range(X.shape[2]):
            independent = g.endpoint_reference(z, time, X[:, :, i])
            np.testing.assert_allclose(
                reference[:, :, i], independent, rtol=4e-14, atol=3e-14
            )
        finite = expm(time * g.polynomial(z)) @ X.reshape(25, -1, order="F")
        np.testing.assert_allclose(
            (reference + leakage + response).reshape(25, -1, order="F"),
            finite,
            rtol=2e-12,
            atol=2e-13,
        )
