"""C.13 variance resolvents with reusable unitary Schur and pivoted band factors."""

from collections import OrderedDict
from inspect import signature
from numbers import Integral
from weakref import WeakKeyDictionary

import numpy as np
from scipy.linalg import norm, schur
from scipy.linalg.lapack import ztrsyl
from scipy.sparse.linalg import LinearOperator, gmres

from ..model import coefficients
from ..model.coefficients import Coefficients
from ..spectral.canonical_bands import CanonicalBands
from ..spectral.tensor import Tensor, correlation_terms

_GMRES_TOL = "rtol" if "rtol" in signature(gmres).parameters else "tol"


_PRIVATE_DENSITY = WeakKeyDictionary()


def _density_matrix(engine, terms, limit=24**2):
    """Assembled rational-potential projection for small finite systems.

    One dense product replaces the separable quadrature terms. Reuse the
    engine's projection when it exists; otherwise assemble one copy per
    engine, shared by its plans, without populating the engine cache.
    """
    if not terms or engine.variance_size > limit:
        return None
    matrix = getattr(engine, "_density_matrix", None)
    if matrix is not None:
        return matrix
    cached = _PRIVATE_DENSITY.get(engine)
    if cached is not None and cached[0] is terms:
        return cached[1]
    n1, n2 = engine.variance_shape
    left = np.stack([(q * B).ravel() for q, _, B in terms])
    right = np.stack([A.ravel() for _, A, _ in terms])
    product = (left.T @ right).reshape(n2, n2, n1, n1)
    matrix = product.transpose(0, 2, 1, 3).reshape(n1 * n2, n1 * n2)
    matrix.setflags(write=False)
    _PRIVATE_DENSITY[engine] = (terms, matrix)
    return matrix


class VarianceResolvent:
    """Shift-independent setup for one finite canonical transform generator.

    The second Schur factor acts on the smaller variance axis. 'schur' uses
    two Schur factors and LAPACK TRSYL. 'tridiagonal' preserves the other
    factor's three bands. 'auto' chooses the two-Schur method at small cutoffs.
    """

    def __init__(self, engine, args, method="auto"):
        if method not in ("auto", "schur", "tridiagonal"):
            raise ValueError("Unknown variance resolvent method")
        c = (
            args
            if isinstance(args, Coefficients)
            else coefficients(engine.params, args)
        )
        self.shape = engine.variance_shape
        self.size = engine.variance_size
        self.bands = tuple(
            CanonicalBands.from_factor(f, c.b[i], c.c[i], self.shape[i])
            for i, f in enumerate(engine.params.factors)
        )
        self.scalar = c.j
        density = engine.density if c.density_weight and engine.params.premium else ()
        self.correction = Tensor(
            self.shape,
            correlation_terms(c, engine.bases),
            c.density_weight,
            density,
            _density_matrix(engine, density),
        )
        self.coupled = bool(self.correction.terms)
        self.swapped = self.shape[0] < self.shape[1]
        first, second = self.bands[::-1] if self.swapped else self.bands
        self.first = first
        self.method = method
        if method == "auto":
            self.method = "schur" if max(self.shape) <= 32 else "tridiagonal"
        self.S, self.U = schur(second.dense(), output="complex")
        if self.method == "schur":
            self.T, self.V = schur(first.dense(), output="complex")
        self._shifts = OrderedDict()
        self._contour_factors = {}

    def shifted(self, shift):
        """Reuse shift-specific factors across terminal states and adjoint solves."""
        if not np.isfinite(shift):
            raise ValueError("Expected a finite shift")
        key = complex(shift)
        if key not in self._shifts:
            solver = ShiftedVariance(self, key)
            if len(self._shifts) == 8:
                self._shifts.popitem(last=False)
            self._shifts[key] = solver
        self._shifts.move_to_end(key)
        return self._shifts[key]

    def action(self, x, *, adjoint=False, independent=False):
        """Apply A or A* to one variance coefficient matrix."""
        x = np.asarray(x)
        if x.shape != self.shape:
            raise ValueError("Expected a variance coefficient matrix")
        a, b = self.bands
        value = (self.scalar.conjugate() if adjoint else self.scalar) * x
        value = value + a.action(x, adjoint) + b.action(x.T, adjoint).T
        if self.coupled and not independent:
            value += (
                self.correction.adjoint(x) if adjoint else self.correction.action(x)
            )
        return value


class ShiftedVariance:
    """Solve (shift I − A) on arrays of shape (N1, N2, ...).

    adjoint=True or transpose=True applies the conjugate or ordinary transpose
    of this same shifted system. The preconditioner always includes the exact
    independent two-factor generator and scalar potential.
    """

    def __init__(self, plan, shift):
        self.plan, self.shift = plan, shift
        offset = shift - plan.scalar
        if plan.method == "tridiagonal":
            self.factors = [
                plan.first.shifted(offset - lam) for lam in plan.S.diagonal()
            ]
        else:
            self.triangle = -plan.T.copy(order="F")
            self.triangle.flat[:: len(plan.T) + 1] += offset
            self.right = plan.S.conj()
        self.last_iterations = ()
        self.last_relative_residuals = ()

    def _independent(self, x, adjoint):
        p = self.plan
        # Arrays with leading batch dimension permit strided GEMM on both axes.
        batch = x.swapaxes(0, 1) if p.swapped else x
        columns = np.moveaxis(batch, -1, 0) @ p.U.conj()
        if p.method == "schur":
            columns = p.V.conj().T @ columns
            left, right = ("C", "N") if adjoint else ("N", "C")
            for i, rhs in enumerate(columns):
                value, scale, info = ztrsyl(
                    self.triangle,
                    self.right,
                    rhs,
                    trana=left,
                    tranb=right,
                    isgn=-1,
                )
                if info or scale <= 0:
                    raise np.linalg.LinAlgError("Singular Schur Sylvester equation")
                # LAPACK solves for scale*rhs to protect triangular substitution.
                columns[i] = value / scale
            columns = p.V @ columns
        else:
            count = len(self.factors)
            for j in range(count) if adjoint else reversed(range(count)):
                rhs = columns[:, :, j]
                if adjoint:
                    rhs = rhs + columns[:, :, :j] @ p.S[:j, j].conj()
                else:
                    rhs = rhs + columns[:, :, j + 1 :] @ p.S[j, j + 1 :]
                columns[:, :, j] = (
                    self.factors[j].solve(rhs.T, "C" if adjoint else "N").T
                )
        batch = np.moveaxis(columns @ p.U.T, 0, -1)
        return batch.swapaxes(0, 1) if p.swapped else batch

    def solve(
        self,
        rhs,
        *,
        independent=False,
        transpose=False,
        adjoint=False,
        rtol=1e-11,
        maxiter=None,
        iteration="gmres",
    ):
        """Apply the inverse and verify each full, unpreconditioned residual.

        'neumann' tries up to twelve defect corrections before switching to
        preconditioned GMRES. Both methods retain every finite correlation
        and rational-potential term. Set independent=True for the reference.
        """
        p = self.plan
        x = np.asarray(rhs)
        if (
            x.shape[:2] != p.shape
            or not x.size
            or not np.isfinite(x).all()
            or not np.isfinite(rtol)
            or rtol <= 0
            or transpose
            and adjoint
            or iteration not in ("gmres", "neumann")
            or maxiter is not None
            and (not isinstance(maxiter, Integral) or maxiter < 1)
        ):
            raise ValueError("Invalid variance solve input")
        # An ordinary transpose uses the conjugate of the adjoint solution.
        f = (x.conj() if transpose else x).reshape(*p.shape, -1)
        adj = adjoint or transpose
        z = self.shift.conjugate() if adj else self.shift
        scales = np.maximum(abs(f.real).max(axis=(0, 1)), abs(f.imag).max(axis=(0, 1)))
        scales = np.where(scales == 0, 1.0, np.maximum(np.finfo(float).tiny, scales))
        f = f / scales

        def multiply(v):
            y = v.reshape(p.shape, order="F")
            return (z * y - p.action(y, adjoint=adj, independent=independent)).ravel(
                order="F"
            )

        def precondition(v):
            y = v.reshape(*p.shape, 1, order="F")
            return self._independent(y, adj).ravel(order="F")

        A = LinearOperator((p.size, p.size), dtype=complex, matvec=multiply)
        M = LinearOperator(A.shape, dtype=complex, matvec=precondition)
        values = self._independent(f, adj)
        iterations, residuals = [], []
        for j in range(f.shape[2]):
            b = f[:, :, j].ravel(order="F")
            v = values[:, :, j].ravel(order="F")
            size = norm(b, check_finite=False)
            residual = b - multiply(v)
            count = 0
            if size and p.coupled and not independent:
                if iteration == "neumann":
                    for _ in range(12):
                        previous = norm(residual, check_finite=False)
                        if previous <= rtol * size:
                            break
                        candidate = v + precondition(residual)
                        defect = b - multiply(candidate)
                        if norm(defect, check_finite=False) >= previous:
                            break
                        v, residual = candidate, defect
                        count += 1
                if norm(residual, check_finite=False) > rtol * size:

                    def record(_):
                        nonlocal count
                        count += 1

                    v, info = gmres(
                        A,
                        b,
                        x0=v,
                        M=M,
                        atol=0.0,
                        maxiter=maxiter,
                        callback=record,
                        callback_type="pr_norm",
                        **{_GMRES_TOL: rtol},
                    )
                    if info < 0:
                        raise np.linalg.LinAlgError(
                            "Preconditioned variance GMRES failed"
                        )
            # This check includes rounding from restoring physical RHS scales.
            with np.errstate(over="ignore", invalid="ignore"):
                physical = v * scales[j]
            if not np.isfinite(physical).all():
                raise ArithmeticError(
                    "Variance resolvent result exceeds floating-point range"
                )
            error = norm(b - multiply(physical / scales[j]), check_finite=False)
            if not np.isfinite(error) or error > rtol * size:
                raise ArithmeticError(
                    "Shifted variance residual exceeds requested tolerance"
                )
            values[:, :, j] = physical.reshape(p.shape, order="F")
            iterations.append(count)
            residuals.append(error / size if size else 0.0)
        self.last_iterations, self.last_relative_residuals = (
            tuple(iterations),
            tuple(residuals),
        )
        return (values.conj() if transpose else values).reshape(x.shape)
