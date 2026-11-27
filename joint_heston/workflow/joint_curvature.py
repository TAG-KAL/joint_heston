"""Observed Hessian of the SAME finite direct Laguerre joint likelihood.
Supports Gaussian concurrent/static European, stock, anchored perp mark and
instantaneous funding observations; stationary or fixed initial states. No
parameter differencing, Fourier inversion, or changing likelihood approximation.
"""

import numpy as np

from ..contracts import Forward, Futures, LinearPerpetual, Option, VarianceSwap
from ..contracts.continuous import ContinuousBarrier
from ..contracts.extended import ArithmeticAsian, ContinuousAsian, VarianceOption
from ..contracts.settlement import AnchoredInversePerpetual, PeriodicFunding
from ..differentiation.coordinates import chart_jet
from ..differentiation.real_jets import RealJet
from ..differentiation.second_order import (
    BasisJet,
    Jet,
    laguerre,
    outer,
    parameters,
    solve,
    stack,
)
from ..differentiation.variance_jets import QMomentJet
from ..engine import Engine
from ..observations.direct_filter import DirectReturnFilter
from ..pricing.unified import PricingEngine, Stock
from .curvature import Curvature


def supported(q):
    return (
        isinstance(q.contract, Option)
        and not q.contract.exercise
        and q.quantity == "price"
        or isinstance(q.contract, Stock)
        and q.quantity == "price"
        or isinstance(q.contract, (LinearPerpetual, AnchoredInversePerpetual))
        and q.quantity in ("price", "funding")
        or isinstance(
            q.contract,
            (
                Forward,
                Futures,
                VarianceSwap,
                PeriodicFunding,
                ContinuousBarrier,
                ArithmeticAsian,
                ContinuousAsian,
                VarianceOption,
            ),
        )
    )


def stationary_jet(a, b, p):
    kp, _k, _s, _rho, _kq, _aa, bb, _c12, _c21, _lp, _lq, _sj, _mu, _m, sig, *_ = p
    n = a.n
    den = np.arange(1, n)[:, None] * kp[0] + np.arange(1, n)[None, :] * kp[1]
    d = bb * sig[0] * sig[1]
    base = np.zeros((n, n))
    base[0, 0] = 1

    def pack(x):
        return Jet.pack([v.ravel(order="F") for v in x.a])

    def B(X):
        return pack((d * (a.P.T @ X @ b.P)[1:, 1:]) / den)

    if n == 1:
        return Jet(np.ones(1))
    columns = []
    for i in range((n - 1) ** 2):
        z = np.zeros((n - 1, n - 1))
        z[i % (n - 1), i // (n - 1)] = 1
        X = np.zeros((n, n))
        X[1:, 1:] = z
        columns.append(B(X))
    Y = solve(np.eye((n - 1) ** 2) - stack(columns, axis=1), B(base))
    out = []
    for i, y in enumerate(Y.a):
        x = base.copy() if i == 0 else np.zeros_like(base)
        x[1:, 1:] = y.reshape(n - 1, n - 1, order="F")
        out.append(x.ravel(order="F"))
    return Jet.pack(out)


def objective_jet(cal, P, d, e, mixed, details=False):
    E = Engine(P, cal.n)
    pr = PricingEngine(E, **cal.pricing_settings)
    data = cal.data
    p = parameters(P, d, e, mixed)
    kp, k, s, rho, kq, _aa, bb, c12, c21, _lp, _lq, _sj, _mu, _m, sig, *_ = p
    n = E.n
    a, b = [BasisJet(k[i], s[i], n) for i in range(2)]
    solvers = {}
    payoffs = {}
    moments = QMomentJet(E, p)
    path_cache = {}

    def price(q, V):
        c = q.contract
        S = q.S
        if isinstance(c, VarianceOption):
            from ..differentiation.variance_option import variance_option_jet

            return variance_option_jet(pr, c, V, d, e, mixed, cache=path_cache)
        if isinstance(c, (ArithmeticAsian, ContinuousAsian)):
            from ..differentiation.path_jets import asian_jet

            return asian_jet(pr, c, S, V, d, e, mixed, cache=path_cache)
        if isinstance(c, Stock):
            return Jet(np.full(len(V.v), S * c.multiplier))
        if isinstance(c, Forward):
            return Jet(
                np.full(
                    len(V.v),
                    c.fair_delivery(P, S)
                    if q.quantity == "delivery"
                    else c.value(P, S),
                )
            )
        if isinstance(c, Futures):
            return Jet(np.full(len(V.v), c.mark(P, S)))
        if isinstance(c, VarianceSwap):
            value = moments.variance_strike(c.maturity, V)
            return (
                value
                if q.quantity == "variance"
                else c.notional * np.exp(-P.r * c.maturity) * (value - c.strike)
            )
        if isinstance(c, PeriodicFunding):
            z0, *z = c.contract.basis
            F = S * (z0 + V @ np.array(z)).exp()
            T = c.interval
            if isinstance(c.contract, LinearPerpetual):
                base = F
                E1 = S * np.exp(z0) * moments.terminal(1, z, T, V)
                gain = E1 - base
            else:
                base = 1 / F
                E1 = moments.terminal(0, [-x for x in z], T, V) / (
                    S * np.exp(z0 + (P.r - P.q) * T)
                )
                gain = base - E1
            return gain / (T * (E1 if c.notional_at == "end" else base))
        if isinstance(c, ContinuousBarrier):
            from dataclasses import replace

            from ..differentiation.killed import barrier_jet

            return barrier_jet(
                pr,
                c,
                S,
                V,
                d,
                e,
                mixed,
                vanilla=lambda: price(replace(q, contract=c.option), V),
            )
        if isinstance(c, (LinearPerpetual, AnchoredInversePerpetual)):
            z0, z1, z2 = c.basis
            beta = kp * s * k
            alpha = kp * s
            z = np.array([z1, z2])
            F = S * (z0 + V @ z).exp()
            if q.quantity == "price":
                return F
            f0 = P.r - P.q + (beta * z).sum()
            f = (
                (-kq * z - alpha * z * z)
                if isinstance(c, AnchoredInversePerpetual)
                else z * (rho * sig - kq) + alpha * z * z
            )
            cross = (
                -bb * sig[0] * sig[1] * z1 * z2
                if isinstance(c, AnchoredInversePerpetual)
                else z1 * c21 * sig[0]
                + z2 * c12 * sig[1]
                + bb * sig[0] * sig[1] * z1 * z2
            )
            return f0 + V @ f + cross * (V[:, 0] * V[:, 1]).sqrt()
        stock, fun, left, right = pr.options._payoff(c)
        solver = pr.options.solver(stock)
        x = np.log(S / c.strike)
        scale = S if stock else c.strike if c.payoff == "vanilla" else c.cash
        if c.maturity == 0:
            return Jet(np.full(len(V.v), scale * fun(np.asarray(x))))
        if stock not in solvers:
            solvers[stock] = RealJet(solver.generator, d, e, mixed)
        R = solvers[stock]
        key = (c.kind, c.payoff, c.maturity)
        if key not in payoffs:
            payoffs[key] = R.european_coefficients(solver, c, fun, left, right)
        return (
            scale
            * np.exp(-solver.generator.discount * c.maturity)
            * R.evaluate(payoffs[key], solver, x, V, left, right)
        )

    def gauss(qs, V, C):
        raw = stack([price(q, V) - q.value for q in qs])
        L = np.linalg.cholesky(C)
        res = np.linalg.solve(L, np.eye(len(qs))) @ raw
        return -0.5 * (
            (res * res).sum(axis=0)
            + 2 * np.log(np.diag(L)).sum()
            + len(qs) * np.log(2 * np.pi)
        )

    loss = Jet(0.0)
    res = Jet(np.empty(0))
    if data.quotes:
        raw = stack([price(q, Jet(np.array([q.v])))[0] - q.value for q in data.quotes])
        res = np.linalg.solve(cal.chol, np.eye(len(data.quotes))) @ raw
        loss = 0.5 * (res * res).sum()
    scores = []
    if data.returns:
        F = DirectReturnFilter(E, **cal.filter_settings)
        R = RealJet(F.generator, d, e, mixed)
        K = {}
        p0 = (
            stationary_jet(a, b, p)
            if data.initial_variance is None
            else outer(
                a.values(data.initial_variance[0]), b.values(data.initial_variance[1])
            )
        )
        posterior = (
            p0
            if data.initial_variance is None
            else Jet.pack([x.ravel(order="F") for x in p0.a])
        )
        ll = Jet(0.0)
        if data.concurrent_quotes:
            nq = max(2 * n, 12)
            x, w = laguerre(nq, k[0])
            y, u = laguerre(nq, k[1])
            v1 = s[0] * x
            v2 = s[1] * y
            V = stack(
                [
                    Jet.pack([np.repeat(z, nq) for z in v1.a]),
                    Jet.pack([np.tile(z, nq) for z in v2.a]),
                ],
                axis=1,
            )
            L1 = a.values(v1)
            L2 = b.values(v2)
            L = Jet.pack(
                [
                    z.reshape(n * n, nq * nq, order="F")
                    for z in (L1[:, None, :, None] * L2[None, :, None, :]).a
                ]
            )
            # State points above use C ordering (v2 fastest); reorder columns to match.
            L = L[:, np.arange(nq * nq).reshape(nq, nq, order="F").ravel()]
            W = outer(w, u)
            W = Jet.pack([z.ravel() for z in W.a])
        for i, (r, t) in enumerate(zip(data.returns, data.durations)):
            if t not in K:
                K[t] = R.kernel(t)
            A = (K[t] * F.log.values(-r)[None, :, None]).sum(axis=1)
            shift = 0.0
            if i in data.concurrent_quotes:
                qs = data.concurrent_quotes[i]
                C = data.quote_covariances.get(
                    i, np.diag([q.error_scale**2 for q in qs])
                )
                logq = gauss(qs, V, C)
                shift = float(logq.v.max())
                B = (L * (W * (logq - shift).exp())) @ L.T
                A = A @ B
            posterior = A.T @ posterior
            norm = posterior[0]
            if norm.v <= 0 or not np.isfinite(norm.v):
                raise ValueError("Nonpositive finite joint observation evidence")
            logz = norm.log() + shift
            ll += logz
            scores.append(logz)
            posterior = posterior / norm
        loss -= cal.return_weight * ll
    return (
        (loss, res, stack(scores) if scores else Jet(np.empty(0))) if details else loss
    )


def analytic_joint_curvature(cal, P, free):
    if cal.filter_method != "laguerre" and cal.data.returns:
        raise NotImplementedError(
            "Analytic curvature needs direct Laguerre observation chain"
        )
    qs = list(cal.data.quotes) + [
        q for Q in cal.data.concurrent_quotes.values() for q in Q
    ]
    if not all(supported(q) for q in qs):
        raise NotImplementedError(
            "Analytic joint Hessian supports European, continuous barrier, homogeneous Asian, stock, forward/futures, variance swap and anchored/periodic funding quotes"
        )
    chart = cal.chart
    x = chart.encode(P)
    names = tuple(free)
    idx = [chart.names.index(k) for k in names]
    D = np.eye(len(x))[idx]
    H = np.zeros((len(D), len(D)))
    g = np.zeros(len(D))
    base = cal.evaluate(P).loss
    for i, d in enumerate(D):
        for j, e in enumerate(D[: i + 1]):
            jet = chart_jet(chart, x, d, e)
            u, v, w = [z.copy() for z in (jet.a[2], jet.a[1], jet.a[3])]
            if P.restricted_mode:
                u[17] = v[17] = w[17] = 0.0
            out = objective_jet(cal, P, u, v, w)
            if not np.isclose(out.v, base, rtol=1e-8, atol=1e-8):
                raise ArithmeticError(
                    f"Jet base {out.v} differs from actual objective {base}"
                )
            g[i] = out.a[2]
            H[i, j] = H[j, i] = out.a[3]
    return Curvature(
        H,
        g,
        np.linalg.eigvalsh(H),
        names,
        "ANALYTIC_FINITE_JOINT_HESSIAN",
        None,
        "Exact derivatives of the finite Laguerre likelihood, including moving quote quadrature, normalized posterior and chart curvature; not continuum Fisher information.",
    )


def analytic_joint_jacobian(cal, P, coordinates=None, free=None):
    """Exact finite score and residual Jacobian in constrained coordinates.
    First directions use the same Taylor engine with inactive second direction.
    """
    if cal.data.returns and cal.filter_method != "laguerre":
        raise NotImplementedError(
            "Analytic Jacobian requires direct Laguerre observations"
        )
    qs = list(cal.data.quotes) + [
        q for Q in cal.data.concurrent_quotes.values() for q in Q
    ]
    if not all(supported(q) for q in qs):
        raise NotImplementedError("Unsupported contract in analytic joint Jacobian")
    chart = cal.chart
    x = chart.encode(P) if coordinates is None else np.asarray(coordinates, float)
    names = chart.names if free is None else tuple(free)
    idx = [chart.names.index(k) for k in names]
    base = cal.evaluate(P)
    J = []
    S = []
    G = []
    for i in idx:
        d = np.eye(len(x))[i]
        jet = chart_jet(chart, x, d, np.zeros_like(d))
        u = jet.a[2].copy()
        if P.restricted_mode:
            u[17] = 0.0
        loss, r, s = objective_jet(cal, P, u, np.zeros(19), np.zeros(19), True)
        if (
            not np.isclose(loss.v, base.loss, rtol=1e-8, atol=1e-8)
            or not np.allclose(r.v, base.residuals, rtol=1e-8, atol=1e-8)
            or not np.allclose(s.v, base.log_evidence, rtol=1e-8, atol=1e-8)
        ):
            raise ArithmeticError(
                "Analytic jet objective or evidence differs from actual finite likelihood"
            )
        J.append(r.a[2])
        S.append(s.a[2])
        G.append(loss.a[2])
    return np.column_stack(J), np.column_stack(S), np.asarray(G)
