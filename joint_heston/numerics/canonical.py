"""Cayley variance blocks and diffusion-completed shifted solves (Volume C.12)."""

from collections import OrderedDict
from functools import cached_property
from inspect import signature
from warnings import catch_warnings, simplefilter
from weakref import ref

import numpy as np
from scipy.linalg import LinAlgWarning, eigvalsh, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres


def _parabolic_bound(support, knorm, alpha):
    """Bound the convex support function on intervals and its quadratic tail."""
    h0 = support(0.0)
    # Real native generator implies symmetry about the real axis. Beyond
    # this endpoint h0 + t*knorm - alpha*t*t is decreasing.
    end = max(1.0, knorm / alpha)

    def upper(a, b, fa, fb, depth):
        slope = (fb - fa) / (b - a)
        t = np.clip(slope / (2 * alpha), a, b)
        bound = fa + (t - a) * slope - alpha * t * t
        if (
            bound < alpha * 0.9
            or depth == 0
            or max(fa - alpha * a * a, fb - alpha * b * b) >= alpha
        ):
            return bound
        mid = (a + b) / 2
        fm = support(mid)
        return max(upper(a, mid, fa, fm, depth - 1), upper(mid, b, fm, fb, depth - 1))

    # Beyond end, t*knorm - alpha*t*t <= 0. Using h0 directly
    # avoids cancellation between large terms in this tail bound.
    return max(h0, upper(0.0, end, h0, support(end), 10))


class CanonicalGenerator:
    def __init__(self, generator):
        g = generator
        self.generator = g
        self.log = g.log
        self.n = g.shape[0] * g.shape[1]
        self.d = g.log.dim
        self.shape = (self.n * self.d,) * 2
        self.q = self.log.boundary_modes
        if g.lam and g.return_weight:
            self.jump = g.lam * g.jump_translation.cayley_matrix()
            self.jump_diagonal = np.diag(self.jump).copy() - g.lam
            np.fill_diagonal(self.jump, 0.0)
        else:
            self.jump = np.zeros((self.d, self.d), complex)
            self.jump_diagonal = np.zeros(self.d, complex)
        self._shifts = OrderedDict()
        self._cache_bytes = 0
        self._enclosures = {}

    @staticmethod
    def _variance_matrix(terms):
        return sum(c * np.kron(b, a) for c, a, b in terms)

    @cached_property
    def A0(self):
        g = self.generator
        result = self._variance_matrix(g.variance_terms)
        if g.stock:
            result += self._variance_matrix(g.leverage_terms)
        return result

    @cached_property
    def A1(self):
        g = self.generator
        drift_terms = g.var_terms if g.measure == "Q" else g.var_terms[:2]
        drift = (-1 + 2 * int(g.stock)) * self._variance_matrix(drift_terms)
        return g.return_weight * (
            g.drift * np.eye(self.n) + self._variance_matrix(g.leverage_terms) + drift
        )

    @cached_property
    def A2(self):
        g = self.generator
        return g.return_weight**2 * self._variance_matrix(g.var_terms)

    @cached_property
    def blocks(self):
        blocks = self.polynomial(self.log.frequencies)
        idx = np.arange(self.n)
        blocks[:, idx, idx] += self.jump_diagonal[:, None]
        return blocks

    @cached_property
    def matrix_free(self):
        """C.13 Cayley solver using only one-factor and log-coordinate matrices."""
        return MatrixFreeCanonical(self)

    def endpoint_reference(self, z, time, terminal):
        """Independent continuum reference projected onto both variance bases.

        Backward orientation maps ending payoff coefficients to starting ones.
        Includes continuous scalar log drift; jumps and cross terms are external.
        """
        from ..analytical.mobius import endpoint_action

        g = self.generator
        X = np.asarray(terminal)
        if X.shape[:2] != g.shape[:2]:
            raise ValueError("Expected a two-factor terminal coefficient matrix")
        w = g.return_weight * z
        for i, f in enumerate(g.engine.params.factors):
            kappa = f.kappa_q if g.measure == "Q" else f.kappa_p
            b = f.eta * (w + int(g.stock)) - kappa
            c = 0.5 * w * (w - 1 + 2 * int(g.stock))
            X = np.moveaxis(endpoint_action(f, b, c, time, np.moveaxis(X, i, 0)), 0, i)
        return np.exp(time * w * g.drift) * X

    def endpoint_completion(self, z, time, terminal, *, boundary_integral=False):
        """Reference, projection leakage, and correlated finite response of A(z)."""
        from scipy.linalg import expm
        from scipy.sparse.linalg import expm_multiply

        g = self.generator
        from ..analytical.mobius import endpoint_boundary_correction, endpoint_kernel
        from ..spectral.canonical_bands import CanonicalBands

        reference = self.endpoint_reference(z, time, terminal)
        w = g.return_weight * z
        X = np.asarray(terminal)
        for i, (f, basis) in enumerate(zip(g.engine.params.factors, g.engine.bases)):
            kappa = f.kappa_q if g.measure == "Q" else f.kappa_p
            b = f.eta * (w + int(g.stock)) - kappa
            c = 0.5 * w * (w - 1 + 2 * int(g.stock))
            if boundary_integral:
                flow = endpoint_kernel(
                    f, b, c, time, basis.n
                ) - endpoint_boundary_correction(f, b, c, time, basis.n)
            else:
                single = CanonicalBands.from_factor(f, b, c, basis.n)
                flow = expm(time * single.dense())
            axis_first = np.moveaxis(X, i, 0)
            applied = flow @ axis_first.reshape(basis.n, -1)
            X = np.moveaxis(applied.reshape(axis_first.shape), 0, i)
        independent = np.exp(time * w * g.drift) * X
        full = expm_multiply(
            time * self.polynomial(z),
            np.asarray(terminal).reshape(self.n, -1, order="F"),
        )
        return (
            reference,
            independent - reference,
            full.reshape(X.shape, order="F") - independent,
        )

    def polynomial(self, z):
        z = np.asarray(z)[..., None, None]
        return self.A0 + z * (self.A1 + z * self.A2)

    def modes(self, x):
        return self.log.to_modes(np.asarray(x).reshape(self.d, self.n, -1))

    def native(self, x):
        return self.log.from_modes(x).reshape(self.shape[0], -1)

    def jump_action(self, x, adjoint=False):
        J = self.jump.conj().T if adjoint else self.jump
        return (J @ x.reshape(self.d, -1)).reshape(x.shape)

    def mode_action(self, x, adjoint=False):
        blocks = self.blocks.conj().transpose(0, 2, 1) if adjoint else self.blocks
        diffusion = self.A2.T if adjoint else self.A2
        boundary = np.einsum("k,knr->nr", self.q.conj(), x)
        return (
            blocks @ x
            - self.q[:, None, None] * (diffusion @ boundary)
            + self.jump_action(x, adjoint)
        )

    def action(self, x, adjoint=False):
        out = self.native(self.mode_action(self.modes(x), adjoint)).reshape(x.shape)
        return out if np.iscomplexobj(x) else out.real

    def shifted(self, shift, time=1.0, adjoint=False, *, method="dense", **controls):
        if method == "matrix_free":
            return self.matrix_free.shifted(shift, time, adjoint, **controls)
        if controls:
            raise ValueError("Inner solve controls require the matrix-free backend")
        if method != "dense":
            raise ValueError("Unknown canonical shifted solve method")
        if not np.isfinite(shift) or not np.isfinite(time) or time < 0:
            raise ValueError("Expected a finite shift and nonnegative finite duration")
        # H(z)* = conj(z) I - time G*. Keep both orientations under one
        # cache key so eviction and the byte budget count the LU factors once.
        key = (complex(shift).conjugate() if adjoint else complex(shift), float(time))
        if key in self._shifts:
            self._shifts.move_to_end(key)
            op = self._shifts[key]
        else:
            op = ShiftedCanonical(self, *key)
            budget = 128 * 1024**2
            while self._shifts and self._cache_bytes + op.nbytes > budget:
                self._cache_bytes -= self._shifts.popitem(last=False)[1].nbytes
            if op.nbytes <= budget:
                self._shifts[key] = op
                self._cache_bytes += op.nbytes
        return op.adjoint_solver if adjoint else op

    @cached_property
    def hermitian_parts(self):
        def parts(A):
            AH = A.conj().swapaxes(-1, -2)
            return (A + AH) / 2, (A - AH) / (2j)

        return tuple(parts(A) for A in (self.blocks, self.jump, -self.A2))

    def enclosure(self, time, alpha):
        if not np.isfinite([time, alpha]).all() or time < 0 or alpha <= 0:
            raise ValueError(
                "Expected a positive contour parameter and nonnegative finite duration"
            )
        key = (time, alpha)
        if key in self._enclosures:
            return self._enclosures[key]
        # For the defect take the largest eigenvalue including its null space.
        (H, K), (J, L), (D, E) = self.hermitian_parts
        qq = np.vdot(self.q, self.q).real

        def support(t):
            return time * (
                np.linalg.eigvalsh(H + t * K)[:, -1].max()
                + eigvalsh(J + t * L, subset_by_index=[self.d - 1, self.d - 1])[0]
                + qq
                * max(
                    0.0,
                    eigvalsh(D + t * E, subset_by_index=[self.n - 1, self.n - 1])[0],
                )
            )

        knorm = time * (
            np.max(abs(np.linalg.eigvalsh(K)))
            + np.linalg.norm(L, 2)
            + qq * np.linalg.norm(E, 2)
        )
        beta = _parabolic_bound(support, knorm, alpha)
        if len(self._enclosures) >= 16:
            self._enclosures.clear()
        self._enclosures[key] = beta
        return beta


class ShiftedCanonical:
    def __init__(self, G, shift, time):
        self.G, self.shift, self.time, self.adjoint = G, shift, time, False
        blocks = G.blocks
        variance = G.A2
        I = np.eye(G.n)
        self.inverse = np.linalg.inv(shift * I - time * blocks)
        S = np.einsum("k,kij->ij", abs(G.q) ** 2, self.inverse)
        self.diffusion = time * variance
        with catch_warnings():
            simplefilter("error", LinAlgWarning)
            try:
                self.schur = lu_factor(I + S @ self.diffusion)
            except LinAlgWarning as exc:
                raise np.linalg.LinAlgError(
                    "Singular canonical Woodbury system"
                ) from exc
        self.nbytes = (
            self.inverse.nbytes
            + sum(a.nbytes for a in self.schur)
            + self.diffusion.nbytes
        )

    @property
    def adjoint_solver(self):
        """Conjugate-adjoint view sharing the entire block inverse and central LU."""
        if self.adjoint:
            return self._primal
        view = self._paired() if hasattr(self, "_paired") else None
        if view is not None:
            return view
        view = ShiftedCanonical.__new__(ShiftedCanonical)
        view.G, view.shift, view.time, view.adjoint = (
            self.G,
            self.shift.conjugate(),
            self.time,
            True,
        )
        view.inverse, view.schur, view.diffusion = (
            self.inverse,
            self.schur,
            self.diffusion,
        )
        view.nbytes = self.nbytes
        # A weak view keeps eviction of large factor arrays immediate.
        view._primal = self
        self._paired = ref(view)
        return view

    def _apply_inverse(self, rhs):
        if self.adjoint:
            # Conjugate only the RHS/workspace, never copy the full block stack.
            return (self.inverse.swapaxes(1, 2) @ rhs.conj()).conj()
        return self.inverse @ rhs

    def precondition(self, b):
        x = self._apply_inverse(b)
        moment = np.einsum("k,knr->nr", self.G.q.conj(), x)
        if self.adjoint:
            # V* (I + S* V*)^-1 = (I + V* S*)^-1 V*.
            correction = lu_solve(self.schur, self.diffusion.T @ moment, trans=2)
        else:
            correction = self.diffusion @ lu_solve(self.schur, moment)
        return x - self.G.q[:, None, None] * self._apply_inverse(correction)

    def solve_modes(self, b, rtol=5e-14):
        """Residual-controlled multiple-RHS correction, with GMRES fallback."""
        precondition = self.precondition
        G = self.G
        b = np.asarray(b)
        if b.ndim != 3 or b.shape[:2] != (G.d, G.n) or not b.shape[2]:
            raise ValueError("Expected mode, variance and right-hand-side axes")
        if not np.isfinite(rtol) or rtol <= 0:
            raise ValueError("Positive finite shifted solve tolerance required")

        def action(x):
            return self.shift * x - self.time * G.mode_action(x, self.adjoint)

        # Squaring tiny residuals can produce a zero norm well before the
        # requested relative accuracy is reached. Scale only affected columns.
        dim = G.shape[0]
        peaks = np.max(np.abs(b.reshape(dim, -1)), axis=0)
        if not np.isfinite(peaks).all():
            raise ValueError("Expected finite shifted right-hand sides")
        float_limits = np.finfo(float)
        extreme = (peaks > 0) & (
            (rtol * peaks < np.sqrt(float_limits.tiny))
            | (peaks > np.sqrt(float_limits.max / dim))
        )
        scales = np.where(extreme, np.maximum(float_limits.tiny, peaks), 1.0)
        rescale = np.any(scales != 1.0)
        if rescale:
            b = b / scales
        norms = np.linalg.norm(b.reshape(dim, -1), axis=0)
        limits = rtol * norms

        def finish(x, errors):
            if rescale:
                x *= scales
                # Recheck after rescaling because a subnormal solution can round.
                error = (b - action(x / scales)).reshape(dim, -1)
                errors = np.linalg.norm(error, axis=0)
                if not np.all(errors <= limits):
                    raise ArithmeticError(
                        "Rescaled shifted solution exceeded tolerance"
                    )
                errors *= scales
            return x, errors

        x = precondition(b)
        previous = None
        for iteration in range(12):
            residual = b - action(x)
            errors = np.linalg.norm(residual.reshape(G.shape[0], -1), axis=0)
            if not np.isfinite(errors).all():
                raise ArithmeticError("Nonfinite shifted residual")
            active = errors > limits
            if not np.any(active):
                return finish(x, errors)
            if iteration == 11 or (
                previous is not None and np.any(errors[active] > 2 * previous[active])
            ):
                break
            x += precondition(residual)
            previous = errors

        def linear(f):
            return LinearOperator(
                (dim, dim),
                matvec=lambda v: f(v.reshape(G.d, G.n, 1)).ravel(),
                dtype=complex,
            )

        A, M = linear(action), linear(precondition)
        relative = {"rtol" if "rtol" in signature(gmres).parameters else "tol": rtol}
        for j in np.flatnonzero(active):
            rhs = b[:, :, j].ravel()
            sol, info = gmres(
                A,
                rhs,
                x0=x[:, :, j].ravel(),
                M=M,
                atol=0.0,
                **relative,
            )
            x[:, :, j] = sol.reshape(G.d, G.n)
            if info < 0:
                raise ArithmeticError("Shifted canonical GMRES failed to converge")
        errors = np.linalg.norm((b - action(x)).reshape(dim, -1), axis=0)
        if not np.all(errors <= rtol * norms):
            raise ArithmeticError("Shifted system residual exceeded tolerance")
        return finish(x, errors)

    def solve(self, b, rtol=5e-14):
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.G.shape[0] or not b.size:
            raise ValueError("Expected a native state vector or matrix of columns")
        y, _ = self.solve_modes(self.G.modes(b), rtol)
        return self.G.native(y).reshape(b.shape)


class MatrixFreeCanonical:
    """Cayley block actions with a matrix-free central Woodbury solve."""

    modes = CanonicalGenerator.modes
    native = CanonicalGenerator.native
    action = CanonicalGenerator.action
    jump_action = CanonicalGenerator.jump_action

    def __init__(self, canonical):
        from dataclasses import replace

        from ..model import Arguments, coefficients
        from .variance_resolvent import VarianceResolvent

        g = canonical.generator
        self.generator = g
        self.log, self.d, self.n = g.log, canonical.d, canonical.n
        self.shape, self.q, self.jump = canonical.shape, canonical.q, canonical.jump
        self.plans = []
        unique_plans = {}
        for z, projected_jump in zip(self.log.frequencies, canonical.jump_diagonal):
            w = g.return_weight * z
            # The stock numeraire tilts the weighted canonical coordinate by
            # one. Its scalar is replaced by the actual projected log jump.
            key = (w, projected_jump)
            if key not in unique_plans:
                args = Arguments(z=w + int(g.stock), omega=int(g.measure == "Q"))
                c = replace(
                    coefficients(g.engine.params, args), j=g.drift * w + projected_jump
                )
                unique_plans[key] = VarianceResolvent(g.engine, c)
            self.plans.append(unique_plans[key])
        # Assemble only the frequency multipliers of each variance tensor.
        # Applying each pair to all log modes/RHS in one batch avoids Python
        # loops over log modes during the outer residual and Krylov iterations.
        w = g.return_weight * self.log.frequencies
        self._scalar = np.array([p.scalar for p in self.plans])
        self._mode_terms = []
        for weight, terms in (
            (np.ones_like(w), g.variance_terms),
            (w + int(g.stock), g.leverage_terms),
        ):
            self._mode_terms.extend((c * weight, A, B) for c, A, B in terms if c)
        for i, (c, A, B) in enumerate(g.var_terms):
            drift = (-1 + 2 * int(g.stock)) if g.measure == "Q" else -int(i < 2)
            if c and g.return_weight:
                self._mode_terms.append((c * w * (w + drift), A, B))

        def drop_identity(A):
            return None if np.array_equal(A, np.eye(len(A))) else A

        self._mode_terms = [
            (wgt, drop_identity(A), drop_identity(B)) for wgt, A, B in self._mode_terms
        ]
        self._shifts = OrderedDict()
        self._enclosures = {}

    def diffusion_action(self, b):
        g = self.generator
        n1, n2, _ = g.shape
        # Each RHS is a coefficient matrix X; variance factors act as A X B.T.
        batches = b.T.reshape(-1, n2, n1)
        value = sum(c * (B @ batches @ A.T) for c, A, B in g.var_terms)
        return g.return_weight**2 * value.reshape(-1, self.n).T

    def mode_action(self, x, adjoint=False):
        n1, n2 = self.generator.shape[:2]
        batches = x.transpose(0, 2, 1).reshape(self.d, -1, n2, n1)
        scalar = self._scalar.conj() if adjoint else self._scalar
        value = self.jump_action(x, adjoint) + scalar[:, None, None] * x
        for weight, A, B in self._mode_terms:
            out = batches
            if B is not None:
                out = (B.T if adjoint else B) @ out
            if A is not None:
                out = out @ (A if adjoint else A.T)
            w = weight.conj() if adjoint else weight
            value += w[:, None, None] * out.reshape(self.d, -1, self.n).transpose(
                0, 2, 1
            )
        moment = np.einsum("k,knr->nr", self.q.conj(), x)
        return value - self.q[:, None, None] * self.diffusion_action(moment)

    def shifted(
        self,
        shift,
        time=1.0,
        adjoint=False,
        *,
        preconditioner="woodbury",
        inner_rtol=0.03,
        fallback=True,
    ):
        """Set the right preconditioner and central-system relative tolerance.

        'woodbury' includes the diffusion correction using independent Sylvester
        solves, 'independent' applies just the Sylvester blocks, and 'correlated'
        includes the complete correlated variance blocks in the Woodbury formula.
        """
        if not np.isfinite(shift) or not np.isfinite(time) or time < 0:
            raise ValueError("Expected a finite shift and nonnegative finite duration")
        if (
            preconditioner not in ("woodbury", "independent", "correlated")
            or not 0 < inner_rtol < 1
        ):
            raise ValueError("Invalid matrix-free preconditioner or inner tolerance")
        key = (
            complex(shift),
            float(time),
            bool(adjoint),
            preconditioner,
            float(inner_rtol),
            bool(fallback),
        )
        if key not in self._shifts:
            solver = MatrixFreeShift(self, *key)
            if len(self._shifts) == 8:
                self._shifts.popitem(last=False)
            self._shifts[key] = solver
        self._shifts.move_to_end(key)
        return self._shifts[key]

    @cached_property
    def _block_bounds(self):
        """Hermitian and skew-Hermitian enclosures from the one-factor bands.

        For (H1+iK1) tensor (H2+iK2), enclose each Hermitian Kronecker
        product by the four products of its factor spectral endpoints.
        """
        from scipy.linalg import eigvalsh_tridiagonal

        spans = {}

        def factor_spans(A):
            key = id(A)
            if key not in spans:
                out = []
                for part in ((A + A.T) / 2, (A - A.T) / (2j)):
                    eigen = np.linalg.eigvalsh(part)
                    out.append(np.array([eigen[0], eigen[-1]]))
                spans[key] = out
            return spans[key]

        def spectrum(plan, phase):
            lo = hi = (phase * plan.scalar).real
            for tri in plan.bands:
                diag = (phase * tri.diagonal).real
                off = abs(phase * tri.upper + (phase * tri.lower).conj()) / 2
                e = eigvalsh_tridiagonal(diag, off)
                lo, hi = lo + e[0], hi + e[-1]
            for c, A, B in plan.correction.terms:
                z = phase * c
                fa, fb = factor_spans(A), factor_spans(B)
                for (aa, bb), weight in zip(
                    ((0, 0), (1, 1), (0, 1), (1, 0)),
                    (z.real, -z.real, -z.imag, -z.imag),
                ):
                    values = weight * np.outer(fa[aa], fb[bb])
                    lo += values.min()
                    hi += values.max()
            return lo, hi

        return np.array(
            [(spectrum(p, 1)[1], max(map(abs, spectrum(p, -1j)))) for p in self.plans]
        )

    @cached_property
    def _separable_support_terms(self):
        """One-factor Hermitian majorants for the correlated block support."""
        bases = self.generator.engine.bases
        grams = {}

        def gram(A):
            key = id(A)
            if key not in grams:
                grams[key] = ((A.T @ A + A @ A.T) / 2, np.linalg.norm(A, 2))
            return grams[key]

        blocks = []
        for plan in self.plans:
            corrections = []
            for coeff, A, B in plan.correction.terms:
                left, nl = gram(A)
                right, nr = gram(B)
                ratio = nr / nl  # Tensor.terms skips zero factors.
                positive = A is bases[0].R and B is bases[1].R
                corrections.append(
                    (coeff, left * (ratio / 2), right / (2 * ratio), positive)
                )
            blocks.append(
                (*[band.dense() for band in plan.bands], plan.scalar, corrections)
            )
        return blocks

    def _support_upper(self, slope):
        # For z B⊗A, apply 2 Re(u* v) <= r ||u||² + ||v||²/r with
        # the two possible factor orders and average. The result is a
        # Kronecker sum, so its largest eigenvalue uses one-factor matrices.
        phase = 1 - 1j * slope
        jump = phase * self.jump
        jump_upper = eigvalsh(
            (jump + jump.conj().T) / 2, subset_by_index=[self.d - 1] * 2
        )[0]
        maximum = -np.inf
        for a, b, scalar, corrections in self._separable_support_terms:
            left = (phase * a + phase.conjugate() * a.conj().T) / 2
            right = (phase * b + phase.conjugate() * b.conj().T) / 2
            for coeff, aa, bb, positive in corrections:
                z = phase * coeff
                weight = max(z.real, 0.0) if positive else abs(z)
                left += weight * aa
                right += weight * bb
            upper = (phase * scalar).real
            upper += eigvalsh(left, subset_by_index=[len(a) - 1] * 2)[0]
            upper += eigvalsh(right, subset_by_index=[len(b) - 1] * 2)[0]
            maximum = max(maximum, upper)
        return maximum + jump_upper

    def enclosure(self, time, alpha):
        """Sufficient numerical-range bound in one-factor storage.

        The Hermitian diffusion defect is negative semidefinite. Bounding
        each remaining block plus the log jump gives a conservative contour
        test that can reject contours admitted by the dense support function.
        """
        if not np.isfinite([time, alpha]).all() or time < 0 or alpha <= 0:
            raise ValueError("Invalid contour enclosure controls")
        key = (time, alpha)
        if key not in self._enclosures:
            J = self.jump
            h = np.linalg.eigvalsh((J + J.conj().T) / 2)[-1]
            k = np.max(abs(np.linalg.eigvalsh((J - J.conj().T) / (2j))))
            a, b = self._block_bounds.T
            # A convex combination of block numerical ranges lies in their
            # convex hull; x+y²/(4 alpha) is convex on that hull.
            bound = np.max(time * (a + h) + (time * (b + k)) ** 2 / (4 * alpha))
            if bound >= alpha:
                knorm = time * (max(b) + k)
                interpolated = _parabolic_bound(
                    lambda slope: time * self._support_upper(slope), knorm, alpha
                )
                bound = min(bound, interpolated)
            if len(self._enclosures) >= 16:
                self._enclosures.clear()
            self._enclosures[key] = bound
        return self._enclosures[key]


def _fgmres(action, precondition, rhs, tolerance, *, cycles, restart=20):
    """Restarted right-flexible GMRES on one scaled column.

    V stores orthonormal residual-space vectors. Z stores their separately
    preconditioned images, which may come from different approximate solves.
    Always recompute the original shifted residual before accepting a column.
    """
    dim = len(rhs)
    width = min(restart, dim)
    V = np.empty((width + 1, dim), complex)
    Z = np.empty((width, dim), complex)
    H = np.zeros((width + 1, width), complex)
    x = np.zeros(dim, complex)
    residual = rhs
    iterations = 0
    for _ in range(cycles):
        beta = np.linalg.norm(residual)
        if beta <= tolerance:
            return x, iterations
        V[0] = residual / beta
        target = np.zeros(width + 1, complex)
        target[0] = beta
        for j in range(width):
            iterations += 1
            Z[j] = precondition(V[j])
            w = action(Z[j])
            initial_norm = np.linalg.norm(w)
            basis = V[: j + 1]
            # Two passes of classical Gram-Schmidt preserve orthogonality when
            # a loose inner solve nearly spans an existing Arnoldi direction.
            h = (basis @ w.conj()).conj()
            w -= h @ basis
            update = (basis @ w.conj()).conj()
            w -= update @ basis
            H[: j + 1, j] = h + update
            hnext = np.linalg.norm(w)
            H[j + 1, j] = hnext
            reduced = H[: j + 2, : j + 1]
            y = np.linalg.lstsq(reduced, target[: j + 2], rcond=None)[0]
            estimate = np.linalg.norm(target[: j + 2] - reduced @ y)
            breakdown = hnext <= np.finfo(float).eps * initial_norm
            if estimate <= tolerance or breakdown or j + 1 == width:
                candidate = x + y @ Z[: j + 1]
                residual = rhs - action(candidate)
                if np.linalg.norm(residual) <= tolerance:
                    return candidate, iterations
                if breakdown or j + 1 == width:
                    x = candidate
                    break
            V[j + 1] = w / hnext
    raise ArithmeticError("Flexible GMRES exceeded its shifted residual tolerance")


class MatrixFreeShift(ShiftedCanonical):
    """C.14 independent Sylvester/Woodbury actions and right-flexible GMRES."""

    def __init__(self, G, shift, time, adjoint, preconditioner, inner_rtol, fallback):
        self.G, self.shift, self.time, self.adjoint = G, shift, time, adjoint
        self.method, self.inner_rtol, self.fallback = (
            preconditioner,
            inner_rtol,
            fallback,
        )
        if time == 0 and shift == 0:
            raise np.linalg.LinAlgError("Singular zero-time shift")
        self.blocks = (
            []
            if time == 0
            else [
                p.shifted((shift.conjugate() if adjoint else shift) / time)
                for p in G.plans
            ]
        )
        self.last_iterations = ()
        self.last_relative_residuals = ()
        self.last_preconditioners = ()

    @property
    def adjoint_solver(self):
        return self.G.shifted(
            self.shift.conjugate(),
            self.time,
            not self.adjoint,
            preconditioner=self.method,
            inner_rtol=self.inner_rtol,
            fallback=self.fallback,
        )

    def block_solve(self, k, b, correlated):
        shape = self.G.generator.shape[:2]
        rhs = b.reshape(*shape, -1, order="F")
        if self.time == 0:
            return b / self.shift
        block = self.blocks[k]
        if correlated:
            result = block.solve(rhs, adjoint=self.adjoint, rtol=1e-11, maxiter=8)
        else:
            result = block._independent(rhs, self.adjoint)
        return result.reshape(self.G.n, -1, order="F") / self.time

    def central_action(self, v, *, correlated=False):
        """Apply I + (sum_k |q_k|² D_k^{-1}) time A2 to variance columns."""
        v = np.asarray(v)
        if v.ndim not in (1, 2) or v.shape[0] != self.G.n:
            raise ValueError("Expected variance vector or columns")
        if not self.time or not self.G.generator.return_weight:
            return v.copy()
        rhs = self.time * self.G.diffusion_action(v.reshape(self.G.n, -1))
        total = v.astype(complex, copy=True).reshape(self.G.n, -1)
        for k, weight in enumerate(abs(self.G.q) ** 2):
            total += weight * self.block_solve(k, rhs, correlated)
        return total.reshape(v.shape)

    def _precondition(self, b, method, inner_rtol):
        if self.time == 0:
            return b / self.shift
        G = self.G
        correlated = method == "correlated"
        x = np.stack([self.block_solve(k, rhs, correlated) for k, rhs in enumerate(b)])
        if method == "independent" or not G.generator.return_weight:
            return x
        moment = np.einsum("k,knr->nr", G.q.conj(), x)
        A = LinearOperator(
            (G.n, G.n),
            matvec=lambda v: self.central_action(v, correlated=correlated),
            dtype=complex,
        )
        correction = np.zeros_like(moment)
        relative = {
            "rtol" if "rtol" in signature(gmres).parameters else "tol": inner_rtol
        }
        for j in range(moment.shape[1]):
            rhs = moment[:, j]
            size = np.max(abs(rhs))
            if size:
                scale = max(np.finfo(float).tiny, size)
                unit = rhs / scale
                v, info = gmres(A, unit, atol=0.0, maxiter=8, **relative)
                error = np.linalg.norm(unit - A @ v)
                if (
                    info
                    or not np.isfinite(error)
                    or error > inner_rtol * np.linalg.norm(unit)
                ):
                    raise ArithmeticError(
                        "Matrix-free Woodbury central residual exceeded tolerance"
                    )
                correction[:, j] = scale * v
        diffusion = self.time * G.diffusion_action(correction)
        for k in range(G.d):
            x[k] -= G.q[k] * self.block_solve(k, diffusion, correlated)
        return x

    def precondition(self, b):
        return self._precondition(b, self.method, self.inner_rtol)

    def solve_modes(self, b, rtol=5e-14):
        """Solve the full coupled problem to relative tolerance for each RHS."""
        G = self.G
        b = np.asarray(b)
        if (
            b.ndim != 3
            or b.shape[:2] != (G.d, G.n)
            or not b.shape[2]
            or not np.isfinite(b).all()
        ):
            raise ValueError("Expected finite mode, variance and RHS axes")
        if not np.isfinite(rtol) or rtol <= 0:
            raise ValueError("Expected positive finite outer tolerance")
        states = (G.d, G.n, 1)

        def action(flat):
            x = flat.reshape(states)
            return (self.shift * x - self.time * G.mode_action(x, self.adjoint)).ravel()

        # Scale columns before taking norms. Rescaling the accepted solution
        # can lose bits in the subnormal range, so recheck its physical residual.
        result = np.zeros_like(b, dtype=complex)
        errors = np.zeros(b.shape[-1])
        iterations, methods, residuals = [], [], []
        for j in range(b.shape[-1]):
            rhs = b[:, :, j].ravel()
            scale = max(abs(rhs.real).max(), abs(rhs.imag).max(), np.finfo(float).tiny)
            unit = rhs / scale
            size = np.linalg.norm(unit)
            method = self.method
            if not size:
                iterations.append(0)
                residuals.append(0.0)
                methods.append(method)
                continue

            def solve_column(precondition, cycles):
                # Leave room for rounding when restoring physical units.
                value, count = _fgmres(
                    action, precondition, unit, 0.9 * rtol * size, cycles=cycles
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    physical = value * scale
                if not np.isfinite(physical).all():
                    raise ArithmeticError(
                        "Shifted solution exceeds floating-point range"
                    )
                error = np.linalg.norm(unit - action(physical / scale))
                if not np.isfinite(error) or error > rtol * size:
                    raise ArithmeticError(
                        "Rescaled shifted solution exceeded tolerance"
                    )
                return physical, error, count

            try:
                physical, error, count = solve_column(
                    lambda v: self.precondition(v.reshape(states)).ravel(), 3
                )
            except (ArithmeticError, np.linalg.LinAlgError):
                if not self.fallback:
                    raise
                method = "correlated"

                def full(v):
                    return self._precondition(
                        v.reshape(states), method, min(self.inner_rtol, 1e-10)
                    ).ravel()

                physical, error, count = solve_column(full, 8)
            result[:, :, j] = physical.reshape(states[:2])
            errors[j] = error * scale
            residuals.append(error / size)
            iterations.append(count)
            methods.append(method)
        (
            self.last_iterations,
            self.last_relative_residuals,
            self.last_preconditioners,
        ) = tuple(iterations), tuple(residuals), tuple(methods)
        return result, errors
