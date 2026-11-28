"""Scalar loss adjoints for direct observation kernels and European payoff groups."""

from collections import Counter
from dataclasses import replace

import numpy as np

from ..contracts import Option
from ..contracts.continuous import ContinuousBarrier
from ..differentiation.second_order import Jet, outer
from ..numerics.contour_adjoint import contour_adjoint
from ..numerics.structured_exponential import contour_action
from .joint_curvature import (
    _DirectionalBatch,
    _natural_directions,
    _option_groups,
    _pricing_context,
    analytic_joint_jacobian,
    hessian_vector_operator,
    objective_jet,
    supported,
)


class _Field:
    """A propagated field, its directional tangent and the paired loss weights."""

    def __init__(self, generator, time, terminal, ops, sources, mixed):
        self.G = (
            generator.canonical.matrix_free
            if generator._assembled_canonical_bytes > generator._auto_matrix_budget
            else generator._canonical_backend
        )
        self.time, self.terminal, self.ops, self.sources = time, terminal, ops, sources
        count = 2 if mixed else 1
        seed = np.zeros((count, *terminal.shape))
        seed[0] = terminal
        self.values, self.forward_report = contour_action(
            self.G,
            time,
            seed,
            ops=ops[:count],
            pairs=[[], [(1, 0)]][:count],
            sources=None if sources is None else sources[:count],
        )
        self.weights = np.zeros_like(seed)

    def contraction(self):
        mixed = len(self.values) == 2
        steps = getattr(self.forward_report, "substeps", 1)
        if steps > 1:
            return self._substep_contraction(steps, mixed)
        grad, hvp, report = contour_adjoint(
            self.G,
            self.time,
            self.terminal,
            self.weights[0],
            self.ops,
            sources=self.sources,
            weight_direction=self.weights[1] if mixed else None,
            rule=self.forward_report,
        )
        return hvp if mixed else grad, report

    def _substep_contraction(self, steps, mixed):
        """Discrete adjoint through the forward's m equal substeps.

        Forward y_j = E y_{j-1} + s_h with E = exp(hG). The derivative of
        w^T y_m is sum_j w_j^T (dE y_{j-1} + ds_h) with w_{j-1} = E^T w_j, and
        each term is a single-substep contraction. For an HVP, the forward
        states carry their d-tangent and the cotangents (w, w_d) propagate
        backward as a Taylor pair, which supplies (dE)^T w_j through the
        d-direction operator.
        """
        h = self.time / steps
        count = 2 if mixed else 1
        ops, pairs = self.ops[:count], [[], [(1, 0)]][:count]
        sources = None if self.sources is None else self.sources[:count]
        seed = np.zeros((count, *self.terminal.shape[-2:]))
        seed[0] = self.terminal if self.terminal.ndim == 2 else self.terminal[0]
        if mixed and self.terminal.ndim == 3:
            seed[1] = self.terminal[1]
        states = [seed]
        for _ in range(steps - 1):
            states.append(
                contour_action(
                    self.G, h, states[-1], ops=ops, pairs=pairs, sources=sources
                )[0]
            )
        cotangents = [None] * steps
        cotangents[-1] = self.weights[:count]
        for j in range(steps - 1, 0, -1):
            cotangents[j - 1] = contour_action(
                self.G, h, cotangents[j], adjoint=True, ops=ops, pairs=pairs
            )[0]
        rule = replace(self.forward_report, substeps=1)
        total, report = 0.0, None
        for j in range(steps):
            if j == 0:
                terminal = self.terminal
            else:
                terminal = np.zeros((len(self.ops), *seed.shape[1:]))
                terminal[: len(states[j])] = states[j]
            grad, hvp, report = contour_adjoint(
                self.G,
                h,
                terminal,
                cotangents[j][0],
                self.ops,
                sources=self.sources,
                weight_direction=cotangents[j][1] if mixed else None,
                rule=rule,
            )
            total = total + (hvp if mixed else grad)
        return total, replace(report, substeps=steps)


class _LikelihoodTape:
    """Reverse the normalized physical filter, carrying the common chart tangent."""

    def __init__(self, options, quotes, filter, kernels, option_jets):
        self.steps = []
        self.options, self.quotes = options, quotes
        self.filter, self.kernels = filter, kernels
        self.option_jets = option_jets
        self.score = None

    def quote(self, quote, variance, weight):
        c = quote.contract
        if not isinstance(c, Option) or not c.maturity:
            return
        if self.options._parity(c):
            # The parity offset is constant; the put field carries the weight.
            c = replace(c, kind="put")
        stock, _, _, _ = self.options._payoff(c)
        key = (c.kind, c.payoff, c.maturity)
        field, column = self.quotes[key]
        solver = self.options.solver(stock)
        jet = self.option_jets[stock]
        x = np.log(quote.S / c.strike)
        scale = quote.S if stock else c.strike if c.payoff == "vanilla" else c.cash
        log = solver.log.values(x) * (
            scale * np.exp(-solver.generator.discount * c.maturity)
        )
        left = jet.a.values(variance[:, 0])
        right = jet.b.values(variance[:, 1])
        variance_weight = (left * weight) @ right.T
        for target, component in zip(field.weights, variance_weight.a):
            target[:, column] += np.kron(log, component.ravel(order="F"))

    def reverse(self, return_weight):
        if not self.steps:
            return
        n = self.filter.n
        cotangent = Jet(np.zeros(n))
        e0 = np.eye(1, n)[0]
        for r, t, previous, predicted, A, update, z, posterior in reversed(self.steps):
            # dL/d(raw posterior) includes both normalization and log evidence.
            bar = (cotangent - (cotangent @ posterior + return_weight) * e0) / z
            if update is not None:
                B, L, density, V, qs, score = update
                log_weight = (L.T @ predicted) * (L.T @ bar) * density
                for j, q in enumerate(qs):
                    self.quote(q, V, log_weight * score[j])
                bar = B @ bar
            weight = outer(previous, bar)
            row = self.filter.log.values(-r)
            for target, component in zip(self.kernels[t].weights, weight.a):
                target += np.kron(row[:, None], component)
            cotangent = A @ bar


def _physical_fields(filt, durations, batch):
    fields, kernels = {}, {}
    if filt is not None:
        g = filt.generator
        ops = batch.pack([jet.ops for jet in batch.generator_jets(g)])
        terminal = np.kron(filt.log.delta[:, None], np.eye(filt.n))
        for t in dict.fromkeys(durations):
            field = fields[t] = _Field(g, t, terminal, ops, None, batch.mixed)
            values = [
                a.reshape(filt.n, filt.log.dim, filt.n, order="F") for a in field.values
            ]
            kernels[t] = (values[0], values[1] if batch.mixed else 0, 0, 0)
    return fields, kernels


def _pricing_fields(pricer, data, batch):
    by_coordinate = [({}, {}) for _ in batch.directions]
    groups, lookup = [], {}
    for stock, by_time in _option_groups(pricer, data).items():
        solver = pricer.options.solver(stock)
        g = solver.generator
        jets = list(batch.generator_jets(g))
        ops = batch.pack([jet.ops for jet in jets])
        source = batch.pack([jet.source(solver, 0.0, 1.0).a for jet in jets])
        source = np.stack([v.ravel(order="F") for v in source])
        for (solvers, _), jet in zip(by_coordinate, jets):
            solvers[stock] = jet
        for t, group in by_time.items():
            terminal = np.empty((g.size, len(group)))
            signs = []
            for j, (fun, left, right) in enumerate(group.values()):
                terminal[:, j] = solver.terminal(fun, left, right).coefficients.ravel(
                    order="F"
                )
                signs.append(right - left)
            field = _Field(g, t, terminal, ops, source[:, :, None] * signs, batch.mixed)
            groups.append(field)
            for j, (kind, payoff) in enumerate(group):
                key = (kind, payoff, t)
                lookup[key] = field, j
                components = [v[:, j].reshape(g.shape, order="F") for v in field.values]
                frozen = Jet(*components)
                for _, payoffs in by_coordinate:
                    payoffs[key] = frozen
    return by_coordinate, groups, lookup


def _ineligible(cal, context, mixed):
    data = cal.data
    quotes = [*data.quotes, *(q for qs in data.concurrent_quotes.values() for q in qs)]
    if any(
        not supported(q)
        or isinstance(q.contract, ContinuousBarrier)
        and q.contract.knock == "in"
        for q in quotes
    ):
        return "Contract requires its own analytical propagation"
    if not data.returns:
        if any(isinstance(q.contract, Option) and q.contract.maturity for q in quotes):
            return None
        return "Objective has no direct contour propagation"
    filt = context["direct_filter"]
    if filt is None or filt.observation_method not in ("auto", "kernel"):
        return "Observation plan uses per-direction propagation"
    counts = Counter(data.durations)
    if filt.observation_method == "auto" and 1 in counts.values():
        return "Automatic filtering selected a posterior-directed observation"
    # For each duration retain value and weight, plus both tangents for HVP.
    entries = (4 if mixed else 2) * len(counts) * filt.n * filt.generator.size
    if entries > filt.max_entries:
        return "Primal and adjoint return fields exceed the configured entry budget"
    filt._trim_kernel_cache(filt.max_entries - entries)
    return None


def contour_adjoint_operator(cal, P, free, base_loss=None, base=None):
    """Prepare one calibration point for a gradient and repeated Hessian actions.

    ``base`` is the finite Evaluation already computed at P (or ``base_loss``
    its loss). The directional fallback reuses it and this point's engine,
    pricer and filter caches rather than re-running the forward objective.
    """
    chart = cal.chart
    x = chart.encode(P)
    names = tuple(chart.names if free is None else free)
    if not names or len(set(names)) != len(names):
        raise ValueError("Select distinct free coordinates")
    columns = np.eye(len(x))[[chart.names.index(k) for k in names]]
    context = _pricing_context(cal, P)
    evaluation = base
    if base_loss is None:
        if evaluation is None:
            evaluation = cal.evaluate(P)
        base_loss = evaluation.loss
    base = base_loss

    def apply(direction=None):
        mixed = direction is not None
        d = np.zeros_like(x)
        if mixed:
            direction = np.asarray(direction, float)
            if direction.shape != (len(names),) or not np.isfinite(direction).all():
                raise ValueError(
                    "Expected a finite direction in the selected coordinates"
                )
            if not np.any(direction):
                cal.last_contour_adjoint = {"method": "zero_direction", "reports": ()}
                return direction.copy()
            d = direction @ columns
        reason = _ineligible(cal, context, mixed)
        if reason is None:
            try:
                natural = [
                    _natural_directions(chart, x, c, d, P.restricted_mode)
                    for c in columns
                ]
                batch = _DirectionalBatch(natural, mixed)
                filt = context["direct_filter"]
                fields, frozen_kernels = _physical_fields(
                    filt, cal.data.durations, batch
                )
                pr = context["pricer"]
                jets, option_fields, lookup = _pricing_fields(pr, cal.data, batch)
                tape = _LikelihoodTape(pr.options, lookup, filt, fields, jets[0][0])
                result = np.empty(len(names))
                for i, dirs in enumerate(natural):
                    explicit = objective_jet(
                        cal,
                        P,
                        *dirs,
                        **context,
                        return_kernels=frozen_kernels,
                        option_jets=jets[i],
                        parameter_basis=batch.parameter_bases[i],
                        adjoint_tape=tape if i == 0 else None,
                    )
                    if not np.isclose(explicit.v, base, rtol=1e-8, atol=1e-8):
                        raise ArithmeticError(
                            "Adjoint tape differs from the selected finite objective"
                        )
                    result[i] = explicit.a[3 if mixed else 2]
                tape.reverse(cal.return_weight)
                reports = []
                for field in [*fields.values(), *option_fields]:
                    contribution, report = field.contraction()
                    result += contribution
                    reports.append((field.forward_report, report))
                cal.last_contour_adjoint = {
                    "method": "contour_adjoint",
                    "reports": tuple(reports),
                }
                return result
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
        cal.last_contour_adjoint = {
            "method": "directional_fallback",
            "reason": reason,
            "reports": (),
        }
        if mixed:
            return hessian_vector_operator(
                cal, P, names, base_loss=base, context=context
            )(direction)
        return analytic_joint_jacobian(
            cal, P, x, names, base=evaluation, context=context
        )[2]

    return apply
