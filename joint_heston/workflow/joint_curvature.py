"""Observed Hessian of the SAME finite direct Laguerre joint likelihood.
Supports Gaussian concurrent/static European, stock, anchored perp mark and
instantaneous funding observations; stationary or fixed initial states. No
parameter differencing, Fourier inversion, or changing likelihood approximation.
"""

from collections import Counter
from dataclasses import replace

import numpy as np

from ..contracts import Barrier, Forward, Futures, LinearPerpetual, Option, VarianceSwap
from ..contracts.continuous import ContinuousBarrier
from ..contracts.extended import (
    ArithmeticAsian,
    ContinuousAsian,
    ContinuousLookback,
    DiscreteLookback,
    DiscreteVariance,
    VarianceOption,
)
from ..contracts.funding_rule import FeedbackPerpetual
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
        isinstance(q.contract, FeedbackPerpetual)
        and q.quantity in ("price", "funding")
        or isinstance(q.contract, Barrier)
        and not q.contract.option.exercise
        and q.quantity == "price"
        or isinstance(
            q.contract, (DiscreteLookback, ContinuousLookback, DiscreteVariance)
        )
        and q.quantity == "price"
        or isinstance(q.contract, Option)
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
    shape = (a.n, b.n)
    mixed_shape = (a.n - 1, b.n - 1)
    size = mixed_shape[0] * mixed_shape[1]
    den = np.arange(1, a.n)[:, None] * kp[0] + np.arange(1, b.n)[None, :] * kp[1]
    d = bb * sig[0] * sig[1]
    base = np.zeros(shape)
    base[0, 0] = 1

    def pack(x):
        return Jet.pack([v.ravel(order="F") for v in x.a])

    def B(X):
        return pack((d * (a.P.T @ X @ b.P)[1:, 1:]) / den)

    if size == 0:
        return Jet(base.ravel(order="F"))
    columns = []
    for i in range(size):
        z = np.zeros(mixed_shape)
        z[i % mixed_shape[0], i // mixed_shape[0]] = 1
        X = np.zeros(shape)
        X[1:, 1:] = z
        columns.append(B(X))
    Y = solve(np.eye(size) - stack(columns, axis=1), B(base))
    out = []
    for i, y in enumerate(Y.a):
        x = base.copy() if i == 0 else np.zeros_like(base)
        x[1:, 1:] = y.reshape(mixed_shape, order="F")
        out.append(x.ravel(order="F"))
    return Jet.pack(out)


def objective_jet(
    cal,
    P,
    d,
    e,
    mixed,
    details=False,
    pricer=None,
    direct_filter=None,
    return_kernels=None,
    option_jets=None,
    parameter_basis=None,
    adjoint_tape=None,
):
    pr = (
        pricer
        if pricer is not None
        else PricingEngine(Engine(P, cal.n), **cal.pricing_settings)
    )
    E = pr.engine
    data = cal.data
    p = parameters(P, d, e, mixed) if parameter_basis is None else parameter_basis[0]
    kp, k, s, rho, kq, _aa, bb, c12, c21, _lp, _lq, _sj, _mu, _m, sig, *_ = p
    a, b = (
        [BasisJet(k[i], s[i], E.variance_shape[i]) for i in range(2)]
        if parameter_basis is None
        else parameter_basis[1]
    )
    solvers, payoffs = ({}, {}) if option_jets is None else option_jets
    moments = QMomentJet(E, p, (a, b))
    path_cache = {}

    def price(q, V):
        c = q.contract
        S = q.S
        if isinstance(c, FeedbackPerpetual):
            from ..differentiation.funding_jets import feedback_jet

            return feedback_jet(
                pr, c, S, V, d, e, mixed, quantity=q.quantity, cache=path_cache
            )
        if isinstance(c, Barrier):
            from ..differentiation.linear_events import discrete_barrier_jet

            return discrete_barrier_jet(pr, c, S, V, d, e, mixed, cache=path_cache)
        if isinstance(c, (DiscreteLookback, ContinuousLookback)):
            from ..differentiation.linear_events import lookback_jet

            return lookback_jet(pr, c, S, V, d, e, mixed, cache=path_cache)
        if isinstance(c, DiscreteVariance):
            from ..differentiation.discrete_variance import discrete_variance_jet

            return discrete_variance_jet(pr, c, V, d, e, mixed, cache=path_cache)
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
        offset = 0.0
        if pr.options._parity(c):
            # Exact parity: the offset is constant in the natural coordinates.
            offset = pr.options.parity_offset(c, S)
            c = replace(c, kind="put")
        stock, fun, left, right = pr.options._payoff(c)
        solver = pr.options.solver(stock)
        x = np.log(S / c.strike)
        scale = S if stock else c.strike if c.payoff == "vanilla" else c.cash
        if c.maturity == 0:
            return Jet(np.full(len(V.v), scale * fun(np.asarray(x)) + offset))
        if stock not in solvers:
            solvers[stock] = RealJet(solver.generator, d, e, mixed, p, (a, b))
        R = solvers[stock]
        key = (c.kind, c.payoff, c.maturity)
        if key not in payoffs:
            payoffs[key] = R.european_coefficients(solver, c, fun, left, right)
        return (
            scale
            * np.exp(-solver.generator.discount * c.maturity)
            * R.evaluate(payoffs[key], solver, x, V, left, right)
            + offset
        )

    def gauss(qs, V, C):
        raw = stack([price(q, V) - q.value for q in qs])
        L = np.linalg.cholesky(C)
        res = np.linalg.solve(L, np.eye(len(qs))) @ raw
        if adjoint_tape is not None:
            adjoint_tape.score = -(np.linalg.solve(L.T, np.eye(len(qs))) @ res)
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
        if adjoint_tape is not None:
            weights = np.linalg.solve(cal.chol.T, np.eye(len(data.quotes))) @ res
            for i, q in enumerate(data.quotes):
                adjoint_tape.quote(q, Jet(np.array([q.v])), weights[i])
        loss = 0.5 * (res * res).sum()
    scores = []
    if data.returns and cal.filter_method in (
        "cell_laguerre",
        "positive_grid",
        "guarded_grid",
    ):
        if cal.filter_method == "cell_laguerre":
            from ..observations.cell_jets import CellFilterJet
            from ..observations.cell_laguerre import CellLaguerreFilter

            F = CellLaguerreFilter(E, **cal.filter_settings)
            J = CellFilterJet(F, d, e, mixed)
        else:
            from ..observations.grid_jets import FixedGridJet
            from ..observations.guarded_grid import GuardedGridFilter
            from ..observations.positive_grid import PositiveGridFilter

            cls = (
                GuardedGridFilter
                if cal.filter_method == "guarded_grid"
                else PositiveGridFilter
            )
            F = cls(E, **cal.filter_settings)
            J = FixedGridJet(F, d, e, mixed)
        p0 = (
            J.stationary(data.durations[0])
            if data.initial_variance is None
            else J.initial(data.initial_variance)
            if cal.filter_method == "cell_laguerre"
            else Jet(F.initial(data.initial_variance))
        )
        callbacks = {}
        for i, qs in data.concurrent_quotes.items():
            C = data.quote_covariances.get(i, np.diag([q.error_scale**2 for q in qs]))
            callbacks[i] = lambda V, qs=qs, C=C: gauss(qs, V, C)
        out = J.run(data.returns, data.durations, p0, callbacks)
        loss -= cal.return_weight * out.log_likelihood
        scores = [out.log_evidence[i] for i in range(len(data.returns))]
    elif data.returns:
        F = (
            direct_filter
            if direct_filter is not None
            else DirectReturnFilter(E, **cal.filter_settings)
        )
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
            nq1, nq2 = (max(2 * m, 12) for m in E.variance_shape)
            x, w = laguerre(nq1, k[0])
            y, u = laguerre(nq2, k[1])
            v1 = s[0] * x
            v2 = s[1] * y
            V = stack(
                [
                    Jet.pack([np.repeat(z, nq2) for z in v1.a]),
                    Jet.pack([np.tile(z, nq1) for z in v2.a]),
                ],
                axis=1,
            )
            L1 = a.values(v1)
            L2 = b.values(v2)
            L = Jet.pack(
                [
                    z.reshape(E.variance_size, nq1 * nq2, order="F")
                    for z in (L1[:, None, :, None] * L2[None, :, None, :]).a
                ]
            )
            # State points above use C ordering (v2 fastest); reorder columns to match.
            L = L[:, np.arange(nq1 * nq2).reshape(nq1, nq2, order="F").ravel()]
            W = outer(w, u)
            W = Jet.pack([z.ravel() for z in W.a])
        if return_kernels is None:
            R = RealJet(F.generator, d, e, mixed, p, (a, b))
            observations = R.observations(F, data.returns, data.durations)
        else:

            def contracted(r, t):
                row = F.log.values(-r)
                return Jet.pack(
                    [
                        np.einsum("ikj,k->ij", a, row) if np.ndim(a) else a
                        for a in return_kernels[t]
                    ]
                )

            observations = (
                contracted(r, t) for r, t in zip(data.returns, data.durations)
            )
        for i, (r, t, A) in enumerate(zip(data.returns, data.durations, observations)):
            previous = posterior
            posterior = (
                R.observation_action(r, t, posterior) if A is None else A.T @ posterior
            )
            predicted = posterior
            update = None
            shift = 0.0
            if i in data.concurrent_quotes:
                qs = data.concurrent_quotes[i]
                C = data.quote_covariances.get(
                    i, np.diag([q.error_scale**2 for q in qs])
                )
                logq = gauss(qs, V, C)
                shift = float(logq.v.max())
                density = W * (logq - shift).exp()
                B = (L * density) @ L.T
                posterior = B.T @ posterior
                if adjoint_tape is not None:
                    update = (B, L, density, V, qs, adjoint_tape.score)
            norm = posterior[0]
            if norm.v <= 0 or not np.isfinite(norm.v):
                raise ValueError("Nonpositive finite joint observation evidence")
            logz = norm.log() + shift
            ll += logz
            scores.append(logz)
            posterior = posterior / norm
            if adjoint_tape is not None:
                adjoint_tape.steps.append(
                    (r, t, previous, predicted, A, update, norm, posterior)
                )
        loss -= cal.return_weight * ll
    return (
        (loss, res, stack(scores) if scores else Jet(np.empty(0))) if details else loss
    )


def _pricing_context(cal, P):
    engine = Engine(P, cal.n)
    pricer = PricingEngine(engine, **cal.pricing_settings)
    direct_filter = None
    if cal.data.returns and cal.filter_method == "laguerre":
        direct_filter = DirectReturnFilter(engine, **cal.filter_settings)
    return {"pricer": pricer, "direct_filter": direct_filter}


def _check_curvature_support(cal):
    if (
        cal.filter_method
        not in ("laguerre", "cell_laguerre", "positive_grid", "guarded_grid")
        and cal.data.returns
    ):
        raise NotImplementedError(
            "Analytic curvature requires direct Laguerre or supported fixed physical cell/grid chain"
        )
    qs = list(cal.data.quotes) + [
        q for Q in cal.data.concurrent_quotes.values() for q in Q
    ]
    if not all(supported(q) for q in qs):
        raise NotImplementedError(
            "Analytic joint Hessian supports European, continuous barrier, homogeneous Asian, stock, forward/futures, variance swap and anchored/periodic funding quotes"
        )


def _natural_directions(chart, x, d, e, restricted):
    jet = chart_jet(chart, x, d, e)
    u, v, w = [jet.a[i].copy() for i in (2, 1, 3)]
    if restricted:
        u[17] = v[17] = w[17] = 0.0
    return u, v, w


def analytic_joint_curvature(cal, P, free, european=False, base_loss=None):
    _check_curvature_support(cal)
    chart = cal.chart
    x = chart.encode(P)
    names = tuple(free)
    idx = [chart.names.index(k) for k in names]
    D = np.eye(len(x))[idx]
    H = np.zeros((len(D), len(D)))
    g = np.zeros(len(D))
    context = _pricing_context(cal, P)
    base = cal.evaluate(P).loss if base_loss is None else base_loss
    for i, e in enumerate(D):
        natural = [
            _natural_directions(chart, x, d, e, P.restricted_mode) for d in D[: i + 1]
        ]
        for j, out in enumerate(
            _directional_objectives(cal, P, natural, context, mixed=True)
        ):
            if not np.isclose(out.v, base, rtol=1e-8, atol=1e-8):
                raise ArithmeticError(
                    f"Jet base {out.v} differs from actual objective {base}"
                )
            g[i] = out.a[1]
            H[i, j] = H[j, i] = out.a[3]
    return Curvature(
        H,
        g,
        np.linalg.eigvalsh(H),
        names,
        "ANALYTIC_FINITE_EUROPEAN_HESSIAN"
        if european
        else "ANALYTIC_FINITE_JOINT_HESSIAN",
        None,
        "Matched derivatives of the selected supported finite likelihood, including moving quote quadrature, normalized posterior and chart curvature; not continuum Fisher information.",
    )


class _DirectionalBatch:
    """Pack the live parts of scalar (base, y, x, xy) jets into one hierarchy."""

    def __init__(self, directions, mixed):
        self.directions = directions
        self.mixed = mixed
        self.parameter_bases = [None for _ in directions]
        self.components = [(0, 0)]
        self.pairs = [[]]
        if mixed:
            self.components.append((0, 1))
            self.pairs.append([(1, 0)])
        for coordinate in range(len(directions)):
            i = len(self.components)
            self.components.append((coordinate, 2))
            self.pairs.append([(i, 0)])
            if mixed:
                self.components.append((coordinate, 3))
                self.pairs.append([(i + 1, 0), (i, 1), (1, i)])

    def generator_jets(self, g):
        for i, directions in enumerate(self.directions):
            inputs = self.parameter_bases[i]
            if inputs is None:
                jet = RealJet(g, *directions)
                self.parameter_bases[i] = jet.p, (jet.a, jet.b)
            else:
                jet = RealJet(g, *directions, *inputs)
            yield jet

    def pack(self, tables):
        return [tables[j][k] for j, k in self.components]

    def unpack(self, values, coordinate):
        if self.mixed:
            i = 2 + 2 * coordinate
            return values[0], values[1], values[i], values[i + 1]
        return values[0], 0, values[1 + coordinate], 0


def _shared_directional_kernels(filt, durations, batch):
    """Share full-kernel contour factors across eligible score or HVP directions."""
    if filt is None or filt.observation_method not in ("auto", "kernel"):
        return None
    counts = Counter(durations)
    if filt.observation_method == "auto" and 1 in counts.values():
        return None
    g = filt.generator
    count = len(batch.components)
    times = tuple(counts)
    shared_entries = count * g.size * filt.n * len(times)
    if not g.use_contour(filt.n) or shared_entries > filt.max_entries:
        return None
    filt._trim_kernel_cache(filt.max_entries - shared_entries)
    ops = batch.pack([jet.ops for jet in batch.generator_jets(g)])
    seed = np.zeros((count, g.size, filt.n))
    seed[0] = np.kron(filt.log.delta[:, None], np.eye(filt.n))
    by_coordinate = [{} for _ in batch.directions]
    for t in times:
        result = g.contour_components(seed, t, ops=ops, pairs=batch.pairs)
        if result is None:  # Automatic backend declined this contour.
            return None
        kernels = [a.reshape(filt.n, filt.log.dim, filt.n, order="F") for a in result]
        for j, storage in enumerate(by_coordinate):
            storage[t] = batch.unpack(kernels, j)
    return by_coordinate


def _option_groups(pricer, data):
    by_numeraire = {}
    quotes = [*data.quotes, *(q for qs in data.concurrent_quotes.values() for q in qs)]
    for quote in quotes:
        contract = quote.contract
        if isinstance(contract, ContinuousBarrier) and contract.knock == "in":
            contract = contract.option
        if (
            not isinstance(contract, Option)
            or contract.exercise
            or not contract.maturity
        ):
            continue
        if pricer.options._parity(contract):
            contract = replace(contract, kind="put")
        stock, fun, left, right = pricer.options._payoff(contract)
        by_time = by_numeraire.setdefault(stock, {})
        group = by_time.setdefault(contract.maturity, {})
        group[contract.kind, contract.payoff] = (fun, left, right)
    return by_numeraire


def _shared_directional_options(pricer, data, batch):
    """Batch normalized European terminal payoffs by numeraire and maturity."""
    by_coordinate = [({}, {}) for _ in batch.directions]
    for stock, by_time in _option_groups(pricer, data).items():
        solver = pricer.options.solver(stock)
        g = solver.generator
        eligible = [
            (t, group)
            for t, group in by_time.items()
            if g.use_contour(len(group) * (len(batch.components) - 1))
        ]
        if not eligible:
            continue
        jets = list(batch.generator_jets(g))
        ops = batch.pack([jet.ops for jet in jets])
        for jet, (solvers, _) in zip(jets, by_coordinate):
            solvers[stock] = jet
        # The anchor forcing is linear in right-left for every payoff.
        source_components = batch.pack([jet.source(solver, 0.0, 1.0).a for jet in jets])
        source = np.stack([x.ravel(order="F") for x in source_components])
        # Count only derivative fields reachable from the terminal or forcing.
        live = [True]
        for k, pairs in enumerate(batch.pairs[1:], start=1):
            live.append(
                np.any(source[k]) or any(ops[i].groups and live[j] for i, j in pairs)
            )
        shared_directions = max(1, sum(live[1:]))
        for t, group in eligible:
            seed = np.zeros((len(ops), g.size, len(group)))
            signs = []
            for j, (fun, left, right) in enumerate(group.values()):
                terminal = solver.terminal(fun, left, right).coefficients
                seed[0, :, j] = terminal.ravel(order="F")
                signs.append(right - left)
            result = g.contour_components(
                seed,
                t,
                ops=ops,
                pairs=batch.pairs,
                sources=source[:, :, None] * signs,
                shared_directions=shared_directions,
            )
            if result is None:  # Automatic contour declined; use the regular jet.
                continue
            for j, (kind, payoff) in enumerate(group):
                components = [x[:, j].reshape(g.shape, order="F") for x in result]
                for i, (_, payoffs) in enumerate(by_coordinate):
                    payoffs[kind, payoff, t] = Jet.pack(batch.unpack(components, i))
    return by_coordinate


def _directional_objectives(cal, P, natural, context, *, mixed, details=False):
    batch = _DirectionalBatch(natural, mixed)
    kernels = _shared_directional_kernels(
        context["direct_filter"], cal.data.durations, batch
    )
    option_jets = _shared_directional_options(context["pricer"], cal.data, batch)
    for i, (u, v, w) in enumerate(natural):
        yield objective_jet(
            cal,
            P,
            u,
            v,
            w,
            details,
            **context,
            return_kernels=None if kernels is None else kernels[i],
            option_jets=option_jets[i],
            parameter_basis=batch.parameter_bases[i],
        )


def hessian_vector_operator(cal, P, free, base_loss=None, context=None):
    """Exact finite Hessian actions at one chart point, with shared pricing context."""
    _check_curvature_support(cal)
    chart = cal.chart
    x = chart.encode(P)
    names = tuple(chart.names if free is None else free)
    if not names or len(set(names)) != len(names):
        raise ValueError("Select distinct free coordinates")
    directions = np.eye(len(x))[[chart.names.index(k) for k in names]]
    context = _pricing_context(cal, P) if context is None else context
    base = cal.evaluate(P).loss if base_loss is None else base_loss

    def apply(vector):
        vector = np.asarray(vector, float)
        if vector.shape != (len(names),) or not np.isfinite(vector).all():
            raise ValueError(
                "Expected a finite vector in the selected chart coordinates"
            )
        if not np.any(vector):
            return np.zeros_like(vector)
        e = vector @ directions
        natural = [
            _natural_directions(chart, x, d, e, P.restricted_mode) for d in directions
        ]
        product = np.empty_like(vector)
        for i, out in enumerate(
            _directional_objectives(cal, P, natural, context, mixed=True)
        ):
            if not np.isclose(out.v, base, rtol=1e-8, atol=1e-8):
                raise ArithmeticError(
                    "Directional jet differs from the finite objective"
                )
            product[i] = out.a[3]
        return product

    return apply


def analytic_joint_jacobian(
    cal, P, coordinates=None, free=None, base=None, context=None
):
    """Exact finite score and residual Jacobian in constrained coordinates."""
    if cal.data.returns and cal.filter_method not in (
        "laguerre",
        "cell_laguerre",
        "positive_grid",
        "guarded_grid",
    ):
        raise NotImplementedError(
            "Analytic Jacobian requires direct Laguerre or supported fixed physical cell/grid chain"
        )
    qs = list(cal.data.quotes) + [
        q for Q in cal.data.concurrent_quotes.values() for q in Q
    ]
    if not all(supported(q) for q in qs):
        raise NotImplementedError("Unsupported contract in analytic joint Jacobian")
    chart = cal.chart
    x = chart.encode(P) if coordinates is None else np.asarray(coordinates, float)
    names = chart.names if free is None else tuple(free)
    if not names:
        raise ValueError("Select at least one free coordinate")
    idx = [chart.names.index(k) for k in names]
    context = _pricing_context(cal, P) if context is None else context
    base = cal.evaluate(P) if base is None else base
    J = []
    S = []
    G = []
    natural = [
        _natural_directions(chart, x, d, np.zeros_like(d), P.restricted_mode)
        for d in np.eye(len(x))[idx]
    ]
    for loss, r, s in _directional_objectives(
        cal, P, natural, context, mixed=False, details=True
    ):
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


def contour_adjoint_curvature(cal, P, free, direction=None):
    """Scalar finite likelihood gradient or directional Hessian by contour adjoints."""
    from .contour_adjoint import contour_adjoint_operator

    return contour_adjoint_operator(cal, P, free)(direction)
