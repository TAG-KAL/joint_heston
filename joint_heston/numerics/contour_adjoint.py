"""Real scalar contractions of C.14.15 adjoints on a complex parabolic contour."""

import numpy as np
from scipy.linalg import norm
from scipy.special import gamma, gammaincc

from .structured_exponential import ContourDiagnostics, _operator_bound


def _norms(columns):
    return np.array([norm(column, check_finite=False) for column in columns.T])


def contour_adjoint(
    G,
    time,
    terminal,
    weights,
    operators,
    *,
    sources=None,
    weight_direction=None,
    rtol=1e-10,
    atol=1e-13,
    alpha=2.0,
    max_intervals=128,
):
    """Return scalar contractions (gradient, optional HVP) and contour diagnostics.

    Terminal and optional constant source arrays have axes (component, state,
    RHS). A two-dimensional terminal is parameter-independent. For a
    gradient, component order is (base, i=0,...,p-1). Supplying
    weight_direction enables the ordering (base, d, 0, 0d, 1, 1d, ...).
    operators uses the same order; G supplies its base, None denotes zero.
    Real weights (state, RHS) contract matching state and terminal columns.
    Their total derivative along d belongs in weight_direction.
    """
    terminal = np.asarray(terminal)
    weights = np.asarray(weights)
    mixed = weight_direction is not None
    if (
        terminal.ndim not in (2, 3)
        or not all(terminal.shape)
        or weights.shape != terminal.shape[-2:]
        or weights.shape[0] != G.shape[0]
        or (terminal.ndim == 3 and len(operators) != len(terminal))
        or len(operators) < (4 if mixed else 2)
        or (mixed and len(operators) % 2)
        or not np.isfinite([time, rtol, atol, alpha]).all()
        or time < 0
        or min(rtol, atol, alpha) <= 0
        or not isinstance(max_intervals, (int, np.integer))
        or max_intervals < 16
    ):
        raise ValueError("Invalid contour adjoint dimensions or controls")
    if mixed:
        weight_direction = np.asarray(weight_direction)
        if weight_direction.shape != weights.shape:
            raise ValueError("The directional cotangent must match the base cotangent")
    if sources is not None:
        sources = np.broadcast_to(sources, (len(operators), *weights.shape))
    arrays = (
        [terminal, weights]
        + ([weight_direction] if mixed else [])
        + ([sources] if sources is not None else [])
    )
    if any(not np.isrealobj(x) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Expected finite real native arrays")
    if terminal.ndim == 2:
        zero = np.broadcast_to(0.0, weights.shape)
        blocks = [terminal] + [zero] * (len(operators) - 1)
        tnorm = np.zeros((len(operators), weights.shape[1]))
        tnorm[0] = _norms(terminal)
    else:
        blocks = terminal
        tnorm = np.stack([_norms(x) for x in terminal])
    indices = range(2, len(operators), 2) if mixed else range(1, len(operators))
    if time == 0:
        grad = np.array([np.vdot(weights, blocks[i]) for i in indices])
        hvp = (
            None
            if not mixed
            else np.array(
                [
                    np.vdot(weight_direction, blocks[i])
                    + np.vdot(weights, blocks[i + 1])
                    for i in indices
                ]
            )
        )
        return grad, hvp, ContourDiagnostics(0, alpha, 0.0, 0.0, 0.0, 0.0, 0.0)

    beta = G.enclosure(time, alpha)
    if not np.isfinite(beta) or beta >= alpha:
        raise ArithmeticError("Adjoint contour failed the numerical range enclosure")
    gap = alpha - beta
    if sources is not None:
        tnorm += time / alpha * np.stack([_norms(x) for x in sources])
    wnorm = _norms(weights)
    opnorm = np.array(
        [
            0.0 if i == 0 or op is None else time * _operator_bound(op)
            for i, op in enumerate(operators)
        ]
    )
    # Coefficients of powers of the resolvent norm, summed over paired RHS.
    majorants = []
    for i in indices:
        majorants.append([wnorm @ tnorm[i], opnorm[i] * (wnorm @ tnorm[0]), 0.0])
    if mixed:
        wdnorm = _norms(weight_direction)
        for i in indices:
            majorants.append(
                [
                    wdnorm @ tnorm[i] + wnorm @ tnorm[i + 1],
                    opnorm[i] * (wdnorm @ tnorm[0] + wnorm @ tnorm[1])
                    + opnorm[1] * (wnorm @ tnorm[i])
                    + opnorm[i + 1] * (wnorm @ tnorm[0]),
                    2 * opnorm[i] * opnorm[1] * (wnorm @ tnorm[0]),
                ]
            )
    powers = np.arange(1, 4)
    shape = (powers + 2) / 2
    majorants = np.asarray(majorants)

    def tail(u):
        integrals = gamma(shape) * gammaincc(shape, alpha * u * u) / (2 * alpha**shape)
        # u >= 1 gives sqrt(1+u^2) <= sqrt(2)*u.
        return (2 * alpha * np.exp(alpha) / np.pi) * (
            majorants @ (2.0 ** ((powers + 1) / 2) * integrals / gap**powers)
        )

    extent = 1.0
    while not np.all((tail_error := tail(extent)) <= atol / 4):
        extent += 0.25
        if extent > 24:
            raise ArithmeticError("Unable to bound adjoint contour tails")

    def operator_action(i, x, adjoint=False):
        if opnorm[i] == 0:
            return 0.0
        return time * operators[i].batch_action(x, adjoint)

    def node(u, solve_rtol):
        shift = alpha * (1 + 1j * u) ** 2
        weight = np.exp(shift) * (2 * alpha / np.pi) * (1 + 1j * u)
        distance = np.hypot(1.0, u) / gap
        R = G.shifted(shift, time)
        RH = R.adjoint_solver

        def solve(factors, b):
            modes, residual = factors.solve_modes(G.modes(b), rtol=solve_rtol)
            return G.native(modes), distance * residual

        def rhs(i):
            return (
                blocks[i] if sources is None else blocks[i] + time / shift * sources[i]
            )

        y, ey = solve(R, rhs(0))
        lam, el = solve(RH, weights)
        if mixed:
            yd, eyd = solve(R, rhs(1) + operator_action(1, y))
            eyd += distance * opnorm[1] * ey
            ld, eld = solve(RH, weight_direction + operator_action(1, lam, True))
            eld += distance * opnorm[1] * el
        pr, err, cross, cross_err = [], [], [], []
        for i in indices:
            c = rhs(i) + operator_action(i, y)
            ec = opnorm[i] * ey
            nc = _norms(c)
            pr.append(np.vdot(lam, c))
            # Pair primal residuals against the actual pulled-back cotangent.
            # The operator norm is needed only for the product of two errors.
            dual_i = _norms(operator_action(i, lam, True)) if opnorm[i] else 0.0
            err.append(el @ (nc + ec) + np.sum(dual_i * ey))
            if mixed:
                cd = rhs(i + 1) + operator_action(i + 1, y) + operator_action(i, yd)
                ecd = opnorm[i + 1] * ey + opnorm[i] * eyd
                cross.append(np.vdot(ld, c) + np.vdot(lam, cd))
                dual_mixed = (
                    _norms(operator_action(i + 1, lam, True)) if opnorm[i + 1] else 0.0
                )
                tangent_dual = (
                    _norms(operator_action(i, ld, True)) if opnorm[i] else 0.0
                )
                cross_err.append(
                    eld @ (nc + ec)
                    + el @ (_norms(cd) + ecd)
                    + np.sum((tangent_dual + dual_mixed) * ey + dual_i * eyd)
                )
        return (weight * np.asarray(pr + cross)).real, abs(weight) * np.asarray(
            err + cross_err
        )

    evaluations = 0
    for solve_rtol in (5e-14, 5e-15, 1e-15):
        count = 8
        previous = total = error = None
        while count <= max_intervals:
            step = extent / count
            if previous is None:
                total = np.zeros(len(majorants))
                error = np.zeros_like(total)
                nodes = range(count + 1)
            else:
                total *= 0.5
                error *= 0.5
                nodes = range(1, count, 2)
            for j in nodes:
                value, residual = node(step * j, solve_rtol)
                evaluations += 1
                factor = step * (0.5 if j in (0, count) else 1.0)
                total += factor * value
                error += factor * residual
            if previous is not None:
                change = abs(total - previous)
                budget = atol + rtol * abs(total)
                if np.all(tail_error + error + change <= budget):
                    return (
                        total[: len(indices)],
                        total[len(indices) :] if mixed else None,
                        ContourDiagnostics(
                            count,
                            alpha,
                            beta,
                            extent,
                            float(tail_error.max()),
                            float(error.max()),
                            float(change.max()),
                            node_evaluations=evaluations,
                        ),
                    )
                if np.all(tail_error + change <= budget):
                    break
            previous = total.copy()
            count *= 2
    raise ArithmeticError(
        f"Adjoint contour failed budgets: maximum solve ratio {max(error / budget):.3g}, refinement ratio {max(change / budget):.3g}"
    )
