"""Residual-controlled shift-and-invert actions for a finite transform generator."""

from functools import cached_property, partial
from numbers import Integral

import numpy as np
from scipy.linalg import (
    cholesky,
    eigvalsh,
    eigvalsh_tridiagonal,
    expm,
    norm,
    schur,
    solve_triangular,
)

from .structured_exponential import contour_action, contour_derivatives, krylov_action


def _log_norm_bound(plan, independent, multiplier=1.0):
    """Bound the largest Hermitian eigenvalue of multiplier*A by tensor factors."""
    bound = (multiplier * plan.scalar).real
    for bands in plan.bands:
        # A unitary diagonal phase makes a Hermitian tridiagonal real.
        off = np.abs(
            (multiplier * bands.upper + (multiplier * bands.lower).conj()) * 0.5
        )
        last = len(bands.diagonal) - 1
        bound += eigvalsh_tridiagonal(
            (multiplier * bands.diagonal).real,
            off,
            select="i",
            select_range=(last, last),
        )[0]
    if not independent:
        for coeff, a, b in plan.correction.terms:
            a = (multiplier * coeff) * a
            # Herm(A ⊗ B) = Re(A) ⊗ Re(B) - Im(A) ⊗ Im(B),
            # with Re and Im denoting Hermitian parts. Eigenvalues of each
            # product are pairwise products, including both signs.
            for left, right in (
                ((a + a.conj().T) / 2, (b + b.conj().T) / 2),
                ((a.conj().T - a) / (2j), (b - b.conj().T) / (2j)),
            ):
                if np.any(left) and np.any(right):
                    left_ends = eigvalsh(left)[[0, -1]]
                    right_ends = eigvalsh(right)[[0, -1]]
                    bound += np.outer(left_ends, right_ends).max()
    return float(bound)


def _dense_log_norm(matrix, multiplier=1.0):
    """Largest Hermitian eigenvalue of multiplier*matrix with a rounding margin."""
    scaled = multiplier * matrix
    hermitian = (scaled + scaled.conj().T) / 2
    last = len(hermitian) - 1
    top = eigvalsh(hermitian, subset_by_index=(last, last), check_finite=False)[0]
    # Hermitian eigensolvers are backward stable: each computed eigenvalue
    # lies within a small multiple of eps*||H|| of an exact one.
    margin = 64 * len(hermitian) * np.finfo(float).eps * norm(hermitian, 1)
    return float(top + margin)


def _variance_log_norm(plan, independent, dense_limit=1024):
    """Euclidean logarithmic norm bound of the finite variance generator.

    A termwise bound adds each correlation and rational-potential term's
    Hermitian extremes and so loses their cancellation against diffusion.
    Up to dense_limit states the exact value of the assembled matrix is used.
    """
    termwise = _log_norm_bound(plan, independent)
    # The independent generator is a Kronecker sum, whose termwise bound is
    # already exact.
    if independent or not plan.coupled or plan.size > dense_limit:
        return termwise
    cache = plan._contour_factors
    matrix = cache[False].matrix if False in cache else _finite_matrix(plan, False)
    return min(termwise, _dense_log_norm(matrix))


class _VarianceAction:
    complex_operator = True

    def __init__(self, plan, independent, rtol):
        self.plan = plan
        self.independent = independent
        self.rtol = max(32 * np.finfo(float).eps, min(1e-11, rtol * 0.1))
        self.shape = (plan.size, plan.size)
        self.log_bound = _variance_log_norm(plan, independent)
        # At very short durations, a pole proportional to 1/time would
        # degenerate into a multiple of the identity (or overflow).
        # Any pole to the right of the logarithmic norm is admissible.
        band_scale = max(abs(plan.scalar), 1.0)
        for bands in plan.bands:
            band_scale += sum(
                np.abs(diag).max(initial=0)
                for diag in (bands.upper, bands.diagonal, bands.lower)
            )
        self.pole_cap = 2 * max(band_scale, self.log_bound + 1.0)

    def enclosure(self, time, alpha):
        return time * self.log_bound

    def action(self, flat, adjoint):
        x = flat.reshape(self.plan.shape, order="F")
        return self.plan.action(x, adjoint=adjoint, independent=self.independent).ravel(
            order="F"
        )

    def shifted(self, shift, time, adjoint):
        pole = self.pole_cap if time < shift / self.pole_cap else shift / time
        solver = self.plan.shifted(pole)
        return _VarianceShift(solver, self.independent, adjoint, self.rtol)


class _VarianceShift:
    def __init__(self, solver, independent, adjoint, rtol):
        self.shape = solver.plan.shape
        self._solve = partial(
            solver.solve, independent=independent, adjoint=adjoint, rtol=rtol
        )

    def solve(self, flat):
        return self._solve(flat.reshape(self.shape, order="F")).ravel(order="F")


def variance_exponential(
    plan,
    time,
    terminal,
    *,
    independent=False,
    rtol=1e-10,
    atol=1e-13,
    max_dimension=64,
    max_substeps=64,
):
    """Apply exp(time*A) to variance coefficient arrays with optional batch axes.

    Supply an Engine.variance_resolvent plan to reuse its Schur and shifted
    factors. With independent=True the action uses the finite independent
    reference, including its scalar potential. The stopping test uses the
    Arnoldi ODE residual and a Euclidean logarithmic-norm growth bound.
    Raises ArithmeticError if the configured Krylov budget is insufficient.
    """
    terminal = np.asarray(terminal, dtype=complex)
    if terminal.shape[:2] != plan.shape or not terminal.size:
        raise ValueError("Expected coefficients with the plan's variance dimensions")
    # The variance generator is complex even for real terminal coefficients.
    rhs = terminal.reshape(plan.size, -1, order="F")
    action = _VarianceAction(plan, independent, rtol)
    result = krylov_action(
        action,
        time,
        rhs,
        rtol=rtol,
        atol=atol,
        max_dimension=max_dimension,
        max_substeps=max_substeps,
    )
    return result.reshape(terminal.shape, order="F")


def _parabola_enclosure(support, skew_norm, alpha):
    """Enclose h(t)-alpha*t² on both sides of zero by convex interpolation."""
    base = support(0.0)
    rectangle = base + skew_norm**2 / (4 * alpha)
    if skew_norm == 0 or rectangle < alpha * 0.9 or base >= alpha:
        return rectangle

    def interval(a, b, fa, fb, levels):
        # The true support function is convex. Its secant is bounded above
        # by the line joining the available endpoint upper bounds.
        slope = (fb - fa) / (b - a)
        top = np.clip(slope / (2 * alpha), a, b)
        upper = fa + (top - a) * slope - alpha * top**2
        if upper < 0.9 * alpha or not levels:
            return upper
        if max(fa - alpha * a**2, fb - alpha * b**2) >= alpha:
            return upper
        mid = (a + b) / 2
        fm = support(mid)
        return max(
            interval(a, mid, fa, fm, levels - 1), interval(mid, b, fm, fb, levels - 1)
        )

    # Beyond this interval, h(t) <= h(0) + |t|*||K|| and the quadratic
    # penalty dominates the linear term. The base bound covers the tails.
    end = skew_norm / alpha
    return max(
        base,
        interval(-end, 0, support(-end), base, 10),
        interval(0, end, base, support(end), 10),
    )


def _kronecker_sum(first, second, scalar):
    matrix = np.kron(np.eye(len(second)), first) + np.kron(second, np.eye(len(first)))
    # Real one-factor bands (real tilts) still carry a complex scalar potential.
    matrix = matrix.astype(np.result_type(matrix, scalar), copy=False)
    matrix.flat[:: len(matrix) + 1] += scalar
    return matrix


def _finite_matrix(plan, independent):
    first, second = plan.bands
    matrix = _kronecker_sum(first.dense(), second.dense(), plan.scalar)
    if not independent and plan.coupled:
        correction = plan.correction
        dense = getattr(correction, "_density_matrix", None)
        terms = correction._terms if dense is not None else correction.terms
        if dense is not None:
            matrix += correction._density_weight * dense
        if terms:
            # Sum q kron(B, A) over all terms with one matrix product, then
            # interleave the indices for column-major vectorization.
            n1, n2 = plan.shape
            left = np.stack([(q * B).ravel() for q, _, B in terms])
            right = np.stack([A.ravel() for _, A, _ in terms])
            product = (left.T @ right).reshape(n2, n2, n1, n1)
            matrix += product.transpose(0, 2, 1, 3).reshape(plan.size, plan.size)
    return matrix


class _SmallSchur:
    def __init__(self, plan, independent):
        self.matrix = _finite_matrix(plan, independent)
        if independent or not plan.coupled:
            first, u1 = (
                (plan.T, plan.V)
                if plan.method == "schur"
                else schur(plan.first.dense(), output="complex")
            )
            second, u2 = plan.S, plan.U
            if plan.swapped:
                first, second, u1, u2 = second, first, u2, u1
            self.triangle = _kronecker_sum(first, second, plan.scalar)
            self.unitary = np.kron(u2, u1)
        else:
            self.triangle, self.unitary = schur(self.matrix, output="complex")
        self.unitary_adjoint = self.unitary.conj().T

    @cached_property
    def adjoint_matrix(self):
        return self.matrix.conj().T


class _SmallShift:
    def __init__(self, factors, shift, time, adjoint):
        self.factors = factors
        self.time, self.shift, self.adjoint = time, shift, adjoint
        self.triangle = -time * factors.triangle
        self.triangle.flat[:: len(self.triangle) + 1] += (
            shift.conjugate() if adjoint else shift
        )

    def _solve(self, rhs):
        factors = self.factors
        modes = solve_triangular(
            self.triangle,
            factors.unitary_adjoint @ rhs,
            trans="C" if self.adjoint else "N",
            check_finite=False,
            overwrite_b=True,
        )
        return factors.unitary @ modes

    def solve_modes(self, rhs, *, rtol):
        scales = np.maximum(abs(rhs.real).max(axis=0), abs(rhs.imag).max(axis=0))
        scales = np.where(scales == 0, 1.0, scales)
        b = rhs / scales
        matrix = self.factors.adjoint_matrix if self.adjoint else self.factors.matrix
        target = rtol * np.linalg.norm(b, axis=0)
        value = self._solve(b)
        for step in range(3):
            # One product for every RHS verifies the original finite equation,
            # including the backward error of the Schur decomposition.
            residual = b - self.shift * value + self.time * (matrix @ value)
            norms = np.linalg.norm(residual, axis=0)
            if np.all(norms <= target):
                return value * scales, norms * scales
            if step < 2:
                value += self._solve(residual)
        raise ArithmeticError("Shifted Schur solve failed the native residual check")


class _VarianceContour:
    def __init__(self, plan, independent, dense_shift_limit=64):
        self.plan = plan
        self.independent = independent
        self.shape = (plan.size, plan.size)
        self.dense_shift_limit = dense_shift_limit

    @cached_property
    def small_factors(self):
        cache = self.plan._contour_factors
        key = self.independent or not self.plan.coupled
        if key not in cache:
            cache[key] = _SmallSchur(self.plan, key)
        return cache[key]

    @cached_property
    def _log_norm(self):
        return _variance_log_norm(self.plan, self.independent)

    def log_norm(self, time):
        """Upper bound for the logarithmic norm of time*A (contour substeps)."""
        return time * self._log_norm

    @staticmethod
    def native(x):
        return x

    modes = native

    def enclosure(self, time, alpha):
        plan, independent = self.plan, self.independent
        skew_norm = max(
            _log_norm_bound(plan, independent, 1j * time),
            _log_norm_bound(plan, independent, -1j * time),
            0.0,
        )

        def support(t):
            return _log_norm_bound(plan, independent, time * (1 - 1j * t))

        beta = _parabola_enclosure(support, skew_norm, alpha)
        if beta < alpha or plan.size > 1024:
            return beta
        # A sum of termwise bounds can lose cancellations between the
        # independent and correlation terms. Refine small finite systems.
        mat = (
            self.small_factors.matrix
            if plan.size <= self.dense_shift_limit
            else _finite_matrix(plan, independent)
        )
        h, k = (time / 2) * (mat + mat.conj().T), (time / (2j)) * (mat - mat.conj().T)
        # For every unit x, (x* K x)^2 <= x* K^2 x. One positive-
        # definiteness test can thus establish the entire parabolic bound.
        # Limit this dense diagnostic independently from all shifted solves.
        target = 0.75 * alpha
        test = -h - (k @ k) / (4 * alpha)
        test.flat[:: plan.size + 1] += target
        try:
            cholesky(test, lower=True, overwrite_a=True)
        except np.linalg.LinAlgError:
            if plan.size > 256:
                return beta
        else:
            return target
        skew_norm = np.max(np.abs(eigvalsh(k)))
        last = plan.size - 1
        return _parabola_enclosure(
            lambda t: eigvalsh(h + t * k, subset_by_index=(last, last))[0],
            skew_norm,
            alpha,
        )

    def shifted(self, shift, time, adjoint):
        if self.plan.size <= self.dense_shift_limit:
            return _SmallShift(self.small_factors, shift, time, adjoint)
        return _ContourShift(self.plan, self.independent, shift, time, adjoint)


class _ContourShift:
    def __init__(self, plan, independent, shift, time, adjoint):
        self.plan, self.independent = plan, independent
        self.shift, self.time, self.adjoint = shift, time, adjoint

    def solve_modes(self, rhs, *, rtol):
        plan, shift, time = self.plan, self.shift, self.time
        # Solve for unit RHS columns before restoring scale, so that the
        # physical shifted inverse can be divided by time without underflow.
        scales = np.maximum(abs(rhs.real).max(axis=0), abs(rhs.imag).max(axis=0))
        scales = np.where(scales > 0, scales, 1.0)
        b = (rhs / scales).reshape(*plan.shape, -1, order="F")
        if time < abs(shift) / np.sqrt(np.finfo(float).max):
            # Avoid an unrepresentable physical shift. The residual below
            # tests this zeroth order resolvent just like a Sylvester solve.
            value = b / shift
        else:
            pole = (shift.conjugate() if self.adjoint else shift) / time
            value = (
                plan.shifted(pole).solve(
                    b, independent=self.independent, adjoint=self.adjoint, rtol=rtol
                )
                / time
            )
        residual = []
        for j, x in enumerate(np.moveaxis(value, -1, 0)):
            ax = plan.action(x, independent=self.independent, adjoint=self.adjoint)
            residual.append(
                norm(shift * x - time * ax - b[:, :, j], check_finite=False)
            )
        flat = value.reshape(rhs.shape, order="F")
        return flat * scales, np.asarray(residual) * scales


def variance_contour(
    plan, time, terminal, *, independent=False, dense_shift_limit=64, **controls
):
    """Integrate complex variance resolvents on both sides of a parabolic contour.

    Returns the coefficient tensor and the contour's finite-action diagnostics.
    Each shifted residual is measured against the scaled variance equation.
    The enclosure checks both signs of the imaginary numerical range.
    Up to dense_shift_limit total variance states, each contour node shares
    the same dense Schur factors. Set the limit to zero to use structured
    Sylvester shifts at every size.
    """
    if not isinstance(dense_shift_limit, Integral) or dense_shift_limit < 0:
        raise ValueError("dense_shift_limit must be a nonnegative integer")
    terminal = np.asarray(terminal, dtype=complex)
    if terminal.shape[:2] != plan.shape or not terminal.size:
        raise ValueError("Expected coefficients with the plan's variance dimensions")
    rhs = terminal.reshape(plan.size, -1, order="F")
    value, info = contour_action(
        _VarianceContour(plan, independent, dense_shift_limit),
        time,
        rhs[None],
        complex_operator=True,
        **controls,
    )
    return value[0].reshape(terminal.shape, order="F"), info


class TensorCoupling:
    """Taylor coupling adapter: a spectral Tensor acting on native variance columns.

    Columns are column-major vectorized (N1, N2) coefficient matrices. The
    norm bound adds spectral norms of the Kronecker factors and the Frobenius
    norm of an assembled rational-potential projection. When one assembled
    product is cheaper than the separate Kronecker terms (many rational
    quadrature terms at moderate cutoffs), the sum is assembled once.
    """

    def __init__(self, tensor, dense_limit=1024):
        self.shape = n1, n2 = tuple(tensor.shape)
        size = n1 * n2
        terms = list(tensor._terms)
        weight, matrix = tensor._density_weight, tensor._density_matrix
        dense = None if matrix is None or weight == 0 else (weight, matrix)
        bound = sum(abs(q) * norm(A, 2) * norm(B, 2) for q, A, B in terms)
        if dense is not None:
            bound += abs(weight) * norm(matrix)
        self.norm_bound = float(bound)
        self.groups = bool(terms) or dense is not None
        if size <= dense_limit and len(terms) * (n1 + n2) > size:
            assembled = np.zeros((size, size), complex)
            if terms:
                left = np.stack([(q * B).ravel() for q, _, B in terms])
                right = np.stack([A.ravel() for _, A, _ in terms])
                product = (left.T @ right).reshape(n2, n2, n1, n1)
                assembled += product.transpose(0, 2, 1, 3).reshape(size, size)
            if dense is not None:
                assembled += weight * matrix
            terms, dense = [], (1.0, assembled)
        self._terms, self._dense = terms, dense

    def batch_action(self, x, adjoint=False):
        n1, n2 = self.shape
        x = np.asarray(x)
        columns = x.reshape(n1 * n2, -1)
        out = np.zeros(columns.shape, complex)
        if self._terms:
            X = columns.reshape(n1, n2, -1, order="F").transpose(2, 0, 1)
            product = np.zeros(X.shape, complex)
            for q, A, B in self._terms:
                if adjoint:
                    product += np.conj(q) * (A.conj().T @ X @ B.conj())
                else:
                    product += q * (A @ X @ B.T)
            out += product.transpose(1, 2, 0).reshape(n1 * n2, -1, order="F")
        if self._dense is not None:
            weight, matrix = self._dense
            if adjoint:
                out += np.conj(weight) * (matrix.conj().T @ columns)
            else:
                out += weight * (matrix @ columns)
        return out.reshape(x.shape)


def variance_derivatives(
    plan,
    time,
    indices,
    initial,
    operators,
    *,
    independent=False,
    dense_shift_limit=256,
    **controls,
):
    """C.13.18 derivatives of exp(time*A) on variance coefficient arrays.

    A thin wrapper of structured_exponential.contour_derivatives for the
    plan's finite variance generator. initial maps derivative multi-indices
    to (N1, N2[, RHS]) coefficient arrays and operators maps nonzero
    multi-indices to spectral Tensors (ordinary parameter derivatives of A).
    Every requested derivative shares the plan's shifted factors at each
    contour node. Up to dense_shift_limit states the nodes use one dense
    Schur factorization; above it, structured Sylvester shifts.
    Returns (derivatives keyed like indices, diagnostics).

    Engine derivative paths do not select this by default: at cutoffs 16-24
    dense or assembled Krylov Taylor actions were faster, and second-order
    hierarchies often fail the a-priori residual acceptance.
    """
    if not isinstance(dense_shift_limit, Integral) or dense_shift_limit < 0:
        raise ValueError("dense_shift_limit must be a nonnegative integer")
    zero = (0,) * len(tuple(next(iter(indices))))
    if zero not in initial:
        raise ValueError("Supply the base terminal under the zero multi-index")
    shape = np.shape(initial[zero])
    if shape[:2] != plan.shape:
        raise ValueError("Expected coefficients with the plan's variance dimensions")

    def flat(x):
        return np.asarray(x, complex).reshape(plan.size, *shape[2:], order="F")

    values, info = contour_derivatives(
        _VarianceContour(plan, independent, dense_shift_limit),
        time,
        indices,
        {k: flat(x) for k, x in initial.items()},
        {k: TensorCoupling(op) for k, op in operators.items()},
        complex_operator=True,
        **controls,
    )
    return {k: v.reshape(shape, order="F") for k, v in values.items()}, info


def separable_taylor(pairs, operators, initial, time):
    """Exact Taylor-ring exponential of Kronecker-sum generators.

    Each coefficient operators[i] must split as L_i (x) I + I (x) R_i + s_i
    (spectral Tensor.separable()); otherwise None is returned. Within the
    truncated commutative ring, exp(t A(e)) = e^{t s(e)} exp(t L(e)) (x)
    exp(t R(e)), so only one-factor ring exponentials are formed. initial has
    axes (component, N1, N2).
    """
    initial = np.asarray(initial, complex)
    count = len(pairs)
    if initial.ndim != 3 or len(initial) != count:
        raise ValueError("Expected (component, N1, N2) Taylor coefficients")
    n1, n2 = initial.shape[1:]
    left, right, scalar = [None] * count, [None] * count, [0j] * count
    for i, op in enumerate(operators[:count]):
        if op is None or not op.terms:
            continue
        split = op.separable()
        if split is None:
            return None
        left[i], right[i], scalar[i] = split

    def ring_exponential(blocks, n):
        M = np.zeros((count * n, count * n), complex)
        for k, ps in enumerate(pairs):
            for i, j in ps:
                if blocks[i] is not None:
                    M[k * n : (k + 1) * n, j * n : (j + 1) * n] += blocks[i]
        return expm(time * M)[:, :n].reshape(count, n, n)

    EL = ring_exponential(left, n1)
    ER = ring_exponential(right, n2)
    es = ring_exponential([np.array([[s]]) for s in scalar], 1)[:, 0, 0]

    def product(a, b, f):
        return np.stack([sum(f(a[i], b[j]) for i, j in ps) for ps in pairs])

    middle = product(EL, initial, np.matmul)
    middle = product(ER, middle, lambda e, x: x @ e.T)
    return product(es, middle, np.multiply)
