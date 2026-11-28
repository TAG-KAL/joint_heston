"""Structured exponential actions with finite-system acceptance checks."""

from dataclasses import dataclass
from itertools import product
from math import comb, prod
from numbers import Integral

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm, norm
from scipy.special import gamma, gammaincc


@dataclass(frozen=True)
class ContourDiagnostics:
    half_intervals: int
    alpha: float
    beta: float
    extent: float
    tail_bound: float
    solve_bound: float
    refinement_change: float
    rule: str = "nested"
    quadrature_estimate: float = 0.0
    node_evaluations: int = 0
    substeps: int = 1


def _operator_bound(op):
    # Operators that are not plain Kronecker sums can supply their own bound.
    bound = getattr(op, "norm_bound", None)
    if bound is not None:
        return bound
    return sum(
        abs(c) * np.prod([np.linalg.norm(a, 2) for a in factors])
        for c, factors in op.terms
    )


def _column_norms(components):
    """BLAS scales each state vector before squaring it in the Euclidean norm."""
    return np.array(
        [
            [norm(column, check_finite=False) for column in block.T]
            for block in components
        ]
    )


def contour_derivatives(
    G, time, indices, initial, operators, *, sources=None, **controls
):
    """C.13.18b ordinary mixed derivatives of the finite exponential action.

    Request any collection of multi-index tuples of a common length. Supply
    derivative maps of terminal columns, native Tensor3 generators, and
    optional time-independent sources. The zero terminal key gives the column
    shape (native state,) or (native state, RHS). Missing derivatives are zero.
    G supplies the base generator. Return (requested derivatives, diagnostics).
    With complex_operator=True (complex generators such as the variance
    contour) the terminal and source columns may be complex.
    """
    requested = tuple(dict.fromkeys(tuple(index) for index in indices))
    if not requested or not requested[0]:
        raise ValueError("Expected at least one nonempty derivative multi-index")
    dimension = len(requested[0])
    zero = (0,) * dimension
    sources = {} if sources is None else sources
    if zero not in initial or zero in operators:
        raise ValueError(
            "Supply the base terminal in initial and the base generator as G"
        )
    for index in (*requested, *initial, *operators, *sources):
        if len(index) != dimension or any(
            isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in index
        ):
            raise ValueError(
                "Expected nonnegative derivative orders of common dimension"
            )

    closure = set()
    for index in requested:
        closure.update(product(*(range(n + 1) for n in index)))
    ordered = sorted(closure, key=lambda a: (sum(a), a))
    positions = {a: k for k, a in enumerate(ordered)}
    base = np.asarray(initial[zero])
    if base.ndim not in (1, 2) or base.shape[0] != G.shape[0] or not base.size:
        raise ValueError("Invalid base terminal dimensions")

    complex_data = controls.get("complex_operator", False)

    def pack(mapping):
        table = np.zeros(
            (len(ordered), *base.shape), complex if complex_data else float
        )
        for index in closure.intersection(mapping):
            array = np.asarray(mapping[index])
            if array.shape != base.shape or not (complex_data or np.isrealobj(array)):
                raise ValueError(
                    "Derivative columns must match the real base terminal shape"
                )
            table[positions[index]] = array
        return table.reshape(len(ordered), base.shape[0], -1)

    operators_used = [index for index in operators if index in closure]
    ops = [None] + [operators[index] for index in operators_used]
    pairs = []
    for alpha in ordered:
        terms = []
        for i, beta in enumerate(operators_used, start=1):
            remainder = tuple(a - b for a, b in zip(alpha, beta))
            if min(remainder) >= 0:
                multiplicity = prod(comb(a, b) for a, b in zip(alpha, beta))
                terms.append((i, positions[remainder], multiplicity))
        pairs.append(terms)
    values, diagnostics = contour_action(
        G,
        time,
        pack(initial),
        ops=ops,
        pairs=pairs,
        sources=pack(sources) if sources else None,
        **controls,
    )
    return {a: values[positions[a]].reshape(base.shape) for a in requested}, diagnostics


def contour_action(
    G,
    time,
    initial,
    *,
    adjoint=False,
    sources=None,
    ops=None,
    pairs=None,
    rtol=1e-10,
    atol=1e-13,
    alpha=5.0,
    max_intervals=128,
    rule="nested",
    extent=None,
    complex_operator=False,
    max_substeps=64,
):
    """Apply exp(time G), optionally with constant sources and Taylor coupling.

    initial has axes (Taylor component, native state, RHS). Bounds are per
    component and RHS. The nested trapezoid difference and the adaptive
    Gauss–Kronrod error estimate are quadrature diagnostics. An explicit
    half-contour extent must meet the same tail budget as an automatic one.
    Node evaluations count actual shifted-system requests, including retries.
    Set complex_operator for complex native generators or terminal data.
    This evaluates both contour halves without assuming conjugate symmetry.

    When time*G fails the parabolic enclosure, the semigroup property
    x(t) = Phi_{t/m}^m(x0) of the autonomous affine, Taylor-coupled system is
    used with m = 2, 4, ... <= max_substeps equal substeps. All substeps share
    one quadrature rule (alpha, extent and half_intervals in the diagnostics
    describe that per-substep rule; for rule="adaptive" the largest count).
    Each substep's local error bound is propagated to the final time with a
    logarithmic-norm and coupling-norm majorant, and the sum must meet the
    original per-column tolerance. The diagnostics' error fields hold these
    propagated sums.
    """
    initial = np.asarray(initial)
    if (
        initial.ndim != 3
        or initial.shape[1] != G.shape[0]
        or not all(initial.shape)
        or not np.isfinite([time, alpha, rtol, atol]).all()
        or time < 0
        or min(alpha, rtol, atol) <= 0
        or not isinstance(max_intervals, Integral)
        or max_intervals < 1
        or rule not in ("nested", "adaptive")
        or (extent is not None and (not np.isfinite(extent) or extent < 1))
    ):
        raise ValueError("Invalid contour action dimensions or controls")
    sources = None if sources is None else np.broadcast_to(sources, initial.shape)
    if not complex_operator and (
        not np.isrealobj(initial) or not np.isrealobj(sources)
    ):
        raise ValueError("Contour quadrature uses real native input and source columns")
    if not np.isfinite(initial).all() or (
        sources is not None and not np.isfinite(sources).all()
    ):
        raise ValueError("Expected finite contour inputs")
    if pairs is None:
        pairs = [[] for _ in initial]
    else:
        if ops is None or len(pairs) != len(initial):
            raise ValueError(
                "Taylor operators and component pairs must match the initial data"
            )
        # Existing Taylor rings supply coefficient-product pairs. Ordinary
        # derivatives add an explicit positive integer Leibniz multiplicity.
        pairs = [
            [(*pair, 1) if len(pair) == 2 else tuple(pair) for pair in ps if pair[0]]
            for ps in pairs
        ]
        if any(
            not (
                0 < i < len(ops)
                and 0 <= j < k
                and isinstance(weight, Integral)
                and weight > 0
            )
            for k, ps in enumerate(pairs)
            for i, j, weight in ps
        ):
            raise ValueError("Expected lower triangular Taylor coupling")
        pairs = [[term for term in ps if ops[term[0]].groups] for ps in pairs]
    if not isinstance(max_substeps, Integral) or max_substeps < 1:
        raise ValueError("max_substeps must be a positive integer")
    if time == 0:
        return initial.copy(), ContourDiagnostics(
            0, alpha, 0.0, 0.0, 0.0, 0.0, 0.0, rule
        )
    substeps = 1
    beta = G.enclosure(time, alpha)
    while not np.isfinite(beta) or beta >= alpha:
        if 2 * substeps > max_substeps:
            raise ArithmeticError(
                "Parabolic contour failed the numerical-range enclosure"
            )
        substeps *= 2
        beta = G.enclosure(time / substeps, alpha)
    controls = {
        "adjoint": adjoint,
        "sources": sources,
        "ops": ops,
        "pairs": pairs,
        "rtol": rtol,
        "atol": atol,
        "alpha": alpha,
        "max_intervals": max_intervals,
        "rule": rule,
        "extent": extent,
        "complex_operator": complex_operator,
    }
    if substeps == 1:
        value, diagnostics, _ = _contour_step(G, time, beta, initial, **controls)
        return value, diagnostics
    return _contour_substeps(G, time, substeps, beta, initial, controls)


def _coupling_majorant(ops, pairs):
    """Nonnegative lower triangular norms of the Taylor coupling per unit time."""
    C = np.zeros((len(pairs), len(pairs)))
    for k, ps in enumerate(pairs):
        for i, j, weight in ps:
            C[k, j] += weight * _operator_bound(ops[i])
    return C


def _contour_substeps(G, time, substeps, beta, initial, controls):
    """Compose equal contour substeps of an autonomous affine system.

    The local error e_s of substep s evolves by the exact flow of the
    remaining (substeps-1-s) steps. Variation of constants on the block
    triangular Taylor system bounds the component norms of that flow by
    exp(omega*r)*expm(r*C), where omega bounds the logarithmic norm of dt*G
    and C holds the coupling operator norms times dt. Every substep is
    finally accepted with one shared quadrature rule.
    """
    dt = time / substeps
    log_norm = getattr(G, "log_norm", None)
    # beta(alpha) >= sup Re W(dt G) for any alpha. A large alpha leaves
    # only the logarithmic norm plus a negligible skew contribution.
    omega = log_norm(dt) if log_norm is not None else G.enclosure(dt, 1e8)
    if not np.isfinite(omega):
        raise ArithmeticError("Unusable logarithmic norm bound for contour substeps")
    C = dt * _coupling_majorant(controls["ops"], controls["pairs"])
    # transfer[r] bounds the component-wise norms of the flow over r substeps.
    transfer = [np.exp(omega * r) * expm(r * C) for r in range(substeps)]
    gain = substeps * max(1.0, max(T.sum(axis=1).max() for T in transfer))
    rtol, atol, rule = controls["rtol"], controls["atol"], controls["rule"]
    tiny = np.finfo(float).tiny
    # Local errors are usually far below their budgets. Start from an even
    # split and tighten by the propagation gain only when the final check fails.
    tolerances = (atol / substeps, rtol / substeps)
    shared_extent, first = controls["extent"], None

    for _ in range(4 + 2 * int(np.log2(controls["max_intervals"]))):
        value, total, accepted = initial, 0.0, []
        try:
            for s in range(substeps):
                step = dict(controls, extent=shared_extent)
                step["atol"], step["rtol"] = tolerances
                value, diagnostics, error = _contour_step(
                    G, dt, beta, value, first_intervals=first, **step
                )
                accepted.append(diagnostics)
                total = total + transfer[substeps - 1 - s] @ error
        except ArithmeticError:
            if shared_extent is None or controls["extent"] is not None:
                raise
            # A shared extent missed a later substep's tail budget.
            shared_extent, first = None, None
            continue
        extents = {d.extent for d in accepted}
        counts = {d.half_intervals for d in accepted}
        if rule == "nested" and (len(extents) > 1 or len(counts) > 1):
            # Replay every substep with the largest accepted rule.
            shared_extent, first = max(extents), max(counts) // 2
            continue
        budget = atol + rtol * _column_norms(value)
        if np.all(total <= budget):
            weights = [transfer[substeps - 1 - s].max() for s in range(substeps)]
            fields = {
                field: float(
                    sum(w * getattr(d, field) for w, d in zip(weights, accepted))
                )
                for field in (
                    "tail_bound",
                    "solve_bound",
                    "refinement_change",
                    "quadrature_estimate",
                )
            }
            return value, ContourDiagnostics(
                max(counts),
                controls["alpha"],
                beta,
                max(extents),
                rule=rule,
                node_evaluations=sum(d.node_evaluations for d in accepted),
                substeps=substeps,
                **fields,
            )
        # Relative tolerances of intermediate states can exceed the final
        # relative budget. Retry with an absolute share of that budget.
        tightened = (max(budget.min() / gain, tiny), tiny)
        if tightened[0] >= tolerances[0] and tolerances[1] == tiny:
            break
        tolerances = tightened
    raise ArithmeticError(
        "Contour substeps did not meet the propagated per-column tolerance"
    )


def _contour_step(
    G,
    time,
    beta,
    initial,
    *,
    adjoint,
    sources,
    ops,
    pairs,
    rtol,
    atol,
    alpha,
    max_intervals,
    rule,
    extent,
    complex_operator,
    first_intervals=None,
):
    """One contour quadrature; also returns per-(component, RHS) error bounds."""
    first_intervals = 8 if first_intervals is None else max(1, first_intervals)
    gap = alpha - beta
    bounds = {
        i: time * _operator_bound(ops[i]) for i in {i for ps in pairs for i, _, _ in ps}
    }
    B = [G.modes(x) for x in initial]
    F = None if sources is None else [G.modes(x) for x in sources]
    norms = _column_norms(initial)
    if F is not None:
        norms += time / alpha * _column_norms(sources)
    # Coefficient of distance^(-p) in a majorant for each triangular solve.
    polynomials = []
    for k, ps in enumerate(pairs):
        degree = max((len(polynomials[j]) for _, j, _ in ps), default=1)
        coeff = np.zeros((degree + 1, initial.shape[-1]))
        coeff[1] = norms[k]
        for i, j, weight in ps:
            coeff[1 : 1 + len(polynomials[j])] += weight * bounds[i] * polynomials[j]
        polynomials.append(coeff)

    def tail(extent):
        result = np.zeros_like(norms)
        for k, poly in enumerate(polynomials):
            for p in range(1, len(poly)):
                # (1+u²)^((p+1)/2) <= (sqrt(2)*u)^(p+1) for u >= 1.
                a = (p + 2) / 2
                integral = gamma(a) * gammaincc(a, alpha * extent**2) / (2 * alpha**a)
                result[k] += poly[p] * (2 ** ((p + 1) / 2) / gap**p) * integral
        return result * (2 * alpha * np.exp(alpha) / np.pi)

    if extent is None:
        extent = 1.0
        while np.any(tail(extent) > atol / 4):
            extent += 0.25
            if extent > 24:
                raise ArithmeticError("Unable to bound contour tails")
    tail_error = tail(extent)
    if not np.all(tail_error <= atol / 4):
        raise ArithmeticError("Contour extent fails the requested tail budget")

    node_evaluations = 0
    solve_rtol = 5e-14
    refined_solve_rtol = 5e-15

    # Components on one dependency level of the Taylor hierarchy share a
    # single multiple-RHS shifted solve (C.13.18-19). Residuals stay per column.
    levels = []
    for ps in pairs:
        levels.append(1 + max((levels[j] for _, j, _ in ps), default=-1))
    groups = [
        [k for k, level in enumerate(levels) if level == depth]
        for depth in range(max(levels) + 1)
    ]
    width = initial.shape[-1]

    def shifted_node(u):
        nonlocal node_evaluations
        node_evaluations += 1
        shift = alpha * (1 + 1j * u) ** 2
        weight = np.exp(shift) * 2 * alpha * (1 + 1j * u) / np.pi
        R = G.shifted(shift, time, adjoint)
        values, errors = [None] * len(pairs), [None] * len(pairs)
        distance_inv = np.hypot(1, u) / gap
        native = {}
        for group in groups:
            rhs, coupling = [], []
            for k in group:
                b = B[k].copy() if F is None else B[k] + time / shift * F[k]
                error = np.zeros(width)
                for i, j, multiplicity in pairs[k]:
                    if j not in native:
                        native[j] = G.native(values[j])
                    b += (time * multiplicity) * G.modes(
                        ops[i].batch_action(native[j], adjoint)
                    )
                    error += multiplicity * bounds[i] * errors[j]
                rhs.append(b)
                coupling.append(error)
            stacked = rhs[0] if len(rhs) == 1 else np.concatenate(rhs, axis=-1)
            value, residual = R.solve_modes(stacked, rtol=solve_rtol)
            for slot, k in enumerate(group):
                columns = slice(slot * width, (slot + 1) * width)
                values[k] = value[..., columns]
                errors[k] = distance_inv * (residual[columns] + coupling[slot])
        return weight * np.array(values), abs(weight) * np.array(errors)

    def node(u):
        upper, error = shifted_node(u)
        if not complex_operator or u == 0:
            return upper, error
        # The weight above includes the factor of two for the half contour.
        lower, lower_error = shifted_node(-u)
        return (upper + lower) / 2, (error + lower_error) / 2

    def native_values(values):
        native = np.stack([G.native(x) for x in values])
        return native if complex_operator else native.real

    if rule == "adaptive":
        # Normalize columns separately so a large terminal direction cannot
        # hide quadrature error in a smaller derivative. Include the integrated
        # solve residual as an additional coordinate in the same error check.
        scales = atol + rtol * norms

        def integrand(u):
            y, e = node(u)
            native = native_values(y)
            return np.concatenate((native, e[:, None, :]), axis=1) / scales[:, None, :]

        def column_norm(x):
            # Sum the physical error norm and the error in integrating the
            # residual bound. This is the norm used by the final budget.
            return (_column_norms(x[:, :-1]) + abs(x[:, -1])).max()

        for _ in range(2):
            integral, estimate, info = quad_vec(
                integrand,
                0.0,
                extent,
                norm=column_norm,
                epsabs=0.25,
                epsrel=0.0,
                limit=max_intervals,
                full_output=True,
            )
            value = integral[:, :-1] * scales[:, None, :]
            residual = abs(integral[:, -1]) * scales
            quadrature = estimate * scales
            budget = atol + rtol * _column_norms(value)
            if info.success and np.all(tail_error + residual + quadrature <= budget):
                return (
                    value,
                    ContourDiagnostics(
                        len(info.intervals),
                        alpha,
                        beta,
                        extent,
                        float(tail_error.max()),
                        float(residual.max()),
                        0.0,
                        rule,
                        float(quadrature.max()),
                        node_evaluations,
                    ),
                    tail_error + residual + quadrature,
                )
            if np.any(residual > budget - tail_error - quadrature):
                solve_rtol = refined_solve_rtol
            scales = budget
        raise ArithmeticError(
            "Adaptive contour quadrature failed the per-column tolerance"
        )

    last = None
    intervals = first_intervals
    total = error = None
    while intervals <= max_intervals:
        h = extent / intervals
        if last is None:
            for j in range(intervals + 1):
                y, e = node(h * j)
                factor = h * (0.5 if j in (0, intervals) else 1.0)
                if total is None:
                    total, error = factor * y, factor * e
                else:
                    total += factor * y
                    error += factor * e
        else:
            total *= 0.5
            error *= 0.5
            for j in range(1, intervals, 2):
                y, e = node(h * j)
                total += h * y
                error += h * e
        value = native_values(total)
        if last is not None:
            change = _column_norms(value - last)
            budget = atol + rtol * _column_norms(value)
            if np.all(tail_error + error + change <= budget):
                return (
                    value,
                    ContourDiagnostics(
                        intervals,
                        alpha,
                        beta,
                        extent,
                        float(tail_error.max()),
                        float(error.max()),
                        float(change.max()),
                        node_evaluations=node_evaluations,
                    ),
                    tail_error + error + change,
                )
            if solve_rtol == refined_solve_rtol and np.any(
                tail_error + error > 2 * budget
            ):
                # The integrated residual bound is nearly mesh independent, so
                # refining the quadrature further cannot meet this budget.
                break
            if solve_rtol > refined_solve_rtol and np.all(
                tail_error + change <= budget
            ):
                # A finer mesh cannot reduce the accumulated shifted residual.
                # Recompute the nodes using their cached factors and a tighter solve.
                solve_rtol = refined_solve_rtol
                last = total = error = None
                intervals = first_intervals
                continue
        last = value
        intervals *= 2
    raise ArithmeticError(
        "Contour tail, solve and nested refinement checks did not meet tolerance"
    )


class _KrylovResidualError(ArithmeticError):
    """The interval needs a smaller step for this Krylov dimension."""


def _arnoldi_estimate(basis, derivatives, initial_norm, log_bound):
    """Projected action and a variation-of-constants error bound at unit time."""
    H = basis.conj().T @ derivatives
    # Orthonormal QR preserves all residual norms and reduces each quadrature
    # product to the dimension of the projected problem.
    residual = np.linalg.qr(derivatives - basis @ H, mode="r")
    unit = np.eye(len(H))[:, 0]
    approx = initial_norm * (basis @ (expm(H) @ unit))
    steps = max(1, int(np.ceil(np.linalg.norm(H, 1) / 1.5)))
    if steps > 2048:
        raise _KrylovResidualError("Krylov residual integral is too stiff")
    dt = 1.0 / steps
    step = expm(dt * H)
    err = 0.0
    state = unit
    remainder_factor = dt / 21 * np.linalg.norm(residual, 2) * np.exp(dt * log_bound)
    for _ in range(steps):
        term = state
        for j in range(20):
            err += dt / (j + 1) * np.linalg.norm(residual @ term)
            term = dt / (j + 1) * (H @ term)
        err += remainder_factor * np.linalg.norm(term)
        state = step @ state
    return approx, initial_norm * np.exp(log_bound) * err


def _krylov_step(
    G,
    time,
    column,
    forcing,
    adjoint,
    beta,
    solver,
    max_dimension,
    atol,
    rtol,
    complex_operator=True,
):
    # Balance the auxiliary coordinate of the constant source. The
    # off-diagonal column in the unit-time augmented generator has norm 1.
    affine = np.any(forcing)
    if affine:
        source_norm = norm(forcing, check_finite=False)
        scaled_force = forcing / source_norm
        v = np.r_[column, time * source_norm]
    else:
        v = column
    initial_norm = norm(v, check_finite=False)
    if initial_norm == 0:
        return column.copy(), 0.0
    v = v / initial_norm
    V, AV = [], []
    log_bound = max(0, beta) + (0.5 if affine else 0.0)
    limit = min(max_dimension, len(v))
    for m in range(1, limit + 1):
        u = v[:-1] if affine else v
        av = time * G.action(u, adjoint)
        if affine:
            av = np.r_[av + scaled_force * v[-1], 0.0]
        V.append(v)
        AV.append(av)
        basis = np.column_stack(V)
        exhausted = m == limit
        if not exhausted:
            solved = solver.solve(
                u + (scaled_force * v[-1] / solver.shift if affine else 0)
            )
            w = np.r_[solved, v[-1] / solver.shift] if affine else solved
            # A real generator with a real shift keeps a real basis for
            # real data. A complex generator maps real data to complex
            # vectors, so the imaginary part must be retained.
            if not (
                complex_operator or np.iscomplexobj(column) or np.iscomplexobj(forcing)
            ):
                w = w.real
            original_length = np.linalg.norm(w)
            for _ in range(2):
                w -= basis @ (basis.conj().T @ w)
            length = np.linalg.norm(w)
            exhausted = length <= 32 * np.finfo(float).eps * original_length
        if m % 4 == 0 or exhausted:
            approx, err = _arnoldi_estimate(
                basis, np.column_stack(AV), initial_norm, log_bound
            )
            physical = approx[: len(column)]
            if err <= atol + rtol * norm(physical, check_finite=False):
                return physical, err
        if exhausted:
            raise _KrylovResidualError(
                "Krylov residual bound exceeded the requested tolerance"
            )
        v = w / length


def krylov_action(
    G,
    time,
    B,
    source=None,
    *,
    adjoint=False,
    rtol=1e-10,
    atol=1e-13,
    max_dimension=64,
    max_substeps=64,
    complex_operator=None,
):
    """Shift-and-invert Arnoldi with residual-controlled time subdivision.

    Each right-hand side restarts independently on a finer uniform time mesh
    when its basis is exhausted. The sum of the propagated local error bounds
    must satisfy the original column tolerance at the final time.
    complex_operator=None reads G.complex_operator (default False). Only a
    real generator may keep a real Arnoldi basis for real data.
    """
    if complex_operator is None:
        complex_operator = bool(getattr(G, "complex_operator", False))
    B = np.asarray(B)
    if (
        not np.isfinite([time, rtol, atol]).all()
        or time < 0
        or min(rtol, atol) <= 0
        or not isinstance(max_dimension, Integral)
        or max_dimension < 1
        or not isinstance(max_substeps, Integral)
        or max_substeps < 1
        or B.ndim not in (1, 2)
        or B.shape[0] != G.shape[0]
        or not all(B.shape)
    ):
        raise ValueError("Invalid Krylov action dimensions or controls")
    shape = B.shape
    B = B.reshape(G.shape[0], -1)
    if source is None:
        source = np.broadcast_to(0.0, B.shape)
    else:
        source = np.asarray(source)
        if source.ndim not in (1, 2) or source.shape[0] != len(B):
            raise ValueError("Expected a source vector or matrix of source columns")
        source = np.broadcast_to(source.reshape(len(B), -1), B.shape)
    if not np.isfinite(B).all() or not np.isfinite(source).all():
        raise ValueError("Expected finite Krylov inputs")
    if time == 0:
        return B.copy().reshape(shape)
    beta = G.enclosure(time, 5.0)
    if not np.isfinite(beta) or beta > 500:
        raise ArithmeticError("Unusable logarithmic norm bound")
    output = []
    for column, forcing in zip(B.T, source.T):
        if not np.any(column) and not np.any(forcing):
            output.append(column.copy())
            continue
        steps = 1
        budget = None
        while True:
            dt, growth = time / steps, max(beta, 0.0) / steps
            solver = G.shifted(max(2.0, 1 + growth), dt, adjoint)
            value, error = column, 0.0
            try:
                for i in range(steps):
                    # A perturbation of the state evolves homogeneously even in
                    # an affine problem. Reserve for its remaining growth.
                    fraction = np.exp(-growth * (steps - 1 - i)) / steps
                    step_atol = fraction * (atol if budget is None else budget)
                    step_rtol = fraction * rtol if budget is None else 0.0
                    value, local_error = _krylov_step(
                        G,
                        dt,
                        value,
                        forcing,
                        adjoint,
                        beta / steps,
                        solver,
                        max_dimension,
                        step_atol,
                        step_rtol,
                        complex_operator,
                    )
                    error = np.exp(growth) * error + local_error
                budget = atol + rtol * norm(value, check_finite=False)
                if error <= budget:
                    output.append(value)
                    break
            except _KrylovResidualError:
                if steps == max_substeps:
                    raise
            if steps == max_substeps:
                raise ArithmeticError("Accumulated Krylov residual exceeded tolerance")
            steps = min(2 * steps, max_substeps)
    return np.column_stack(output).reshape(shape)
