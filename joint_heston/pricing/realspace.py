"""Direct Laguerre generator and bounded-payoff event propagation.
Cash and stock numeraires permit bounded vanilla/digital payoffs. Discrete events
are projected with split real-space quadrature. No Fourier inversion.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import gammaln, ndtr, roots_genlaguerre

from ..direct import LogLaguerre, Tensor3
from ..model import Arguments, state


class RealGenerator:
    _auto_matrix_budget = 32 * 1024**2

    def __init__(
        self,
        engine,
        log,
        measure="Q",
        stock=False,
        jump_nodes=48,
        return_weight=1.0,
        *,
        propagation="auto",
    ):
        if (
            not 0 <= return_weight <= 1
            or stock
            and return_weight != 1
            or measure not in ("P", "Q")
            or stock
            and measure != "Q"
        ):
            raise ValueError("Unknown numeraire")
        if propagation not in (
            "taylor",
            "contour",
            "matrix_free_contour",
            "krylov",
            "matrix_free_krylov",
            "raw",
            "auto",
        ):
            raise ValueError("Unknown propagation backend")
        self.engine = engine
        self.log = log
        self.measure = measure
        self.stock = stock
        self.jump_nodes = jump_nodes
        self.return_weight = return_weight
        P = engine.params
        a, b = engine.bases
        I, J = np.eye(a.n), np.eye(b.n)
        self.shape = (a.n, b.n, log.dim)
        self.size = a.n * b.n * log.dim
        self._replacement = None
        sig = P.arr("sigma")
        eta = P.arr("eta")
        d12 = P.b * sig.prod()
        cross = [
            (eta[0], a.T, J),
            (eta[1], I, b.T),
            (P.c21 * sig[0], a.P, b.R),
            (P.c12 * sig[1], a.R, b.P),
        ]
        _, (_, _, _, G) = engine.operators(Arguments(omega=int(measure == "Q")))
        va = a.s * a.J
        vb = b.s * b.J
        self.drift = P.m if measure == "P" else P.r - P.q - P.chi_q
        self.mu = 0.0 if measure == "P" else P.mu_j_q
        self.lam = P.lambda_p if measure == "P" else P.lambda_q
        if stock:
            self.lam *= np.exp(self.mu + P.sigma_j**2 / 2)
            self.mu += P.sigma_j**2
        self.discount = P.q if stock else P.r if measure == "Q" else 0.0
        self.var_terms = [(0.5, va, J), (0.5, I, vb), (P.a, a.R, b.R)]
        if isinstance(log, LogLaguerre):
            self.jump_translation = log.gaussian_operator(
                return_weight * self.mu, return_weight * P.sigma_j, jump_nodes
            )
        self.variance_terms = [(1, G[0].real, J), (1, I, G[1].real), (d12, a.P, b.P)]
        self.leverage_terms = cross
        self.propagation = propagation
        self.last_contour = None
        self.one = np.outer(I[:, 0], J[:, 0])
        self.var = (
            np.outer(va[:, 0], J[:, 0])
            + np.outer(I[:, 0], vb[:, 0])
            + 2 * P.a * np.outer(a.R[:, 0], b.R[:, 0])
        )

    @cached_property
    def jump_matrix(self):
        if isinstance(self.log, LogLaguerre):
            return self.jump_translation.matrix
        if self.return_weight == 0:
            return np.eye(self.log.dim)
        return self.log.gaussian_jump(
            self.return_weight * self.mu,
            self.return_weight * self.engine.params.sigma_j,
            self.jump_nodes,
        )

    @cached_property
    def _native_tensor(self):
        a, b, d = self.shape
        I, J, K = np.eye(a), np.eye(b), np.eye(d)
        D = self.return_weight * self.log.D1
        H = self.return_weight**2 * self.log.D2
        vterms = []
        # The P log drift omits the cross-factor variance term.
        for i, (q, A, B) in enumerate(self.var_terms):
            drift = -1 + 2 * self.stock if self.measure == "Q" else -int(i < 2)
            vterms.append((q, (A, B, H + drift * D)))
        return Tensor3(
            self.shape,
            [
                *((q, (A, B, K)) for q, A, B in self.variance_terms),
                (self.drift, (I, J, D)),
                (self.lam, (I, J, self.jump_matrix - K)),
            ]
            + vterms
            + [(q, (A, B, D + self.stock * K)) for q, A, B in self.leverage_terms],
        )

    @property
    def G(self):
        """Native tensor used by Taylor propagation and legacy operator callers."""
        return self._native_tensor if self._replacement is None else self._replacement

    @G.setter
    def G(self, value):
        self._replacement = (
            None if value is self.__dict__.get("_native_tensor") else value
        )
        self.__dict__.pop("canonical", None)

    @property
    def _structured(self):
        return self._replacement is None and isinstance(self.log, LogLaguerre)

    @cached_property
    def _raw_trace(self):
        # Dx is skew-symmetric. The remaining Kronecker products factor
        # into traces of variance matrices and scalar log-space traces.
        def variance_trace(terms):
            return sum(q * np.trace(A) * np.trace(B) for q, A, B in terms)

        a, b, d = self.shape
        trace = d * (
            variance_trace(self.variance_terms)
            + self.stock * variance_trace(self.leverage_terms)
        )
        trace -= (
            self.return_weight**2
            * variance_trace(self.var_terms)
            * self.log.weak_spectrum.sum()
        )
        if self.lam and self.return_weight:
            trace += (
                a
                * b
                * self.lam
                * (self.jump_translation.cayley_diagonal().real.sum() - d)
            )
        return trace

    @cached_property
    def canonical(self):
        from ..numerics.canonical import CanonicalGenerator

        if not self._structured:
            raise ValueError(
                "Canonical decomposition requires the unmodified two-sided Laguerre generator"
            )
        return CanonicalGenerator(self)

    def raw_action(self, x, adjoint=False):
        """Separable variance actions and cumulative log derivatives (native basis)."""
        if not self._structured:
            raise ValueError("Raw action requires the original Laguerre generator")
        a, b, d = self.shape
        x = np.asarray(x)
        # Native F order is (a, b, log) per column, so rows are (log, b, a).
        X = x.reshape(d, b, a, -1).transpose(0, 3, 1, 2)
        packed = self._raw_variance

        def variance(key, V):
            if packed is not None:
                M = packed[key]
                return (V.reshape(-1, a * b) @ (M if adjoint else M.T)).reshape(V.shape)
            return sum(
                q * ((B.T if adjoint else B) @ V @ (A if adjoint else A.T))
                for q, A, B in self._raw_groups[key]
            )

        rw = self.return_weight
        log = self.log
        # Share one lift and first derivative between both log derivatives.
        raw = log.raw_derivative(log.lift(X))
        first = (-rw if adjoint else rw) * log.restrict(raw)
        second = -(rw**2) * log.restrict(log.raw_derivative(raw, transpose=True))
        Y = variance("state", X) + self.drift * first
        Y += variance("leverage", first + int(self.stock) * X)
        # By linearity, one variance pass carries both log derivatives. The P
        # log drift omits the cross-factor variance term (see _native_tensor).
        Y += variance("drift", second + (-1 + 2 * int(self.stock)) * first)
        if self.measure == "P":
            Y += variance("cross", second)
        if self.lam and rw:
            jump = self.jump_translation.transpose if adjoint else self.jump_translation
            Y += self.lam * (jump.apply(X.reshape(d, -1)).reshape(X.shape) - X)
        return Y.transpose(0, 2, 3, 1).reshape(x.shape)

    @cached_property
    def _raw_groups(self):
        drift = self.var_terms if self.measure == "Q" else self.var_terms[:2]
        return {
            "state": self.variance_terms,
            "leverage": self.leverage_terms,
            "drift": drift,
            "cross": self.var_terms[len(drift) :],
        }

    @cached_property
    def _raw_variance(self):
        """Kronecker-packed variance planes, one BLAS multiply per group."""
        a, b, _ = self.shape
        if a * b > 64:
            return None
        return {
            key: sum((q * np.kron(B, A) for q, A, B in terms), np.zeros((a * b,) * 2))
            for key, terms in self._raw_groups.items()
        }

    def _raw_exponential(self, X, t, adjoint, source):
        size = self.size
        initial = X.reshape(size, -1)
        extra = 0
        if source is not None:
            source = np.asarray(source).reshape(size, -1)
            extra = source.shape[1]
            initial = np.vstack(
                [initial, np.broadcast_to(np.eye(extra), (extra, initial.shape[1]))]
            )

        def action(x, transpose=False):
            v = x.reshape(size + extra, -1)
            y = self.raw_action(v[:size], adjoint != transpose)
            if extra:
                if transpose:
                    return np.vstack([y, source.T @ v[:size]]).reshape(x.shape)
                y += source @ v[size:]
                return np.vstack([y, np.zeros_like(v[size:])]).reshape(x.shape)
            return y.reshape(x.shape)

        op = LinearOperator(
            (size + extra,) * 2,
            matvec=action,
            matmat=action,
            rmatvec=lambda x: action(x, True),
            rmatmat=lambda x: action(x, True),
            dtype=float,
        )
        return expm_multiply(t * op, initial, traceA=t * self._raw_trace)[
            :size
        ].reshape(X.shape)

    def use_contour(self, rhs_count, time=None):
        """Whether to propagate on the shared contour.

        Under "auto" with a known duration, choose the faster method from the
        measured crossover: Taylor (expm_multiply) work grows with t*||G||_1,
        while the contour costs a fixed set of shifted factorizations that
        grows with the state size. Including those factorizations on a cold
        call, the contour wins once t*||G||_1 exceeds about 500 for states
        under 2000 and about 2000 above (2026-11-28, single-threaded BLAS,
        DirectEuropean, OptionPricer and filter kernels, sizes 240-11100).
        Without a duration the original batching rule applies.
        """
        if not self._structured:
            return False
        if self.propagation in ("contour", "matrix_free_contour"):
            return True
        if (
            self.propagation != "auto"
            or self.size <= 384
            or self._assembled_canonical_bytes > self._auto_matrix_budget
        ):
            return False
        if time is None:
            return rhs_count > 1
        return time * self._operator_norm > (500.0 if self.size < 2000 else 2000.0)

    @property
    def _operator_norm(self):
        """Cached 1-norm estimate of the current generator (G can be replaced)."""
        cache = getattr(self, "_norm_cache", None)
        if cache is None or cache[0] is not self.G:
            from scipy.sparse.linalg import onenormest

            cache = (self.G, float(onenormest(self.G.operator())))
            self._norm_cache = cache
        return cache[1]

    @property
    def _assembled_canonical_bytes(self):
        d = self.log.dim
        n = self.shape[0] * self.shape[1]
        # Log matrix, d block inverses of size n x n and the n x n central LU.
        return 16 * (d * d + (d + 1) * n**2)

    @property
    def _canonical_backend(self):
        if self.propagation in ("matrix_free_contour", "matrix_free_krylov") or (
            self.propagation in ("contour", "krylov")
            and self._assembled_canonical_bytes > self._auto_matrix_budget
        ):
            return self.canonical.matrix_free
        return self.canonical

    def contour_components(self, initial, time, *, shared_directions=1, **options):
        """Use shared shifts for native (Taylor component, state, RHS) arrays."""
        if not self.use_contour(initial.shape[-1] * shared_directions, time):
            return None
        from ..numerics.structured_exponential import contour_action

        self.last_contour = None
        try:
            values, self.last_contour = contour_action(
                self._canonical_backend, time, initial, **options
            )
            return values
        except (ArithmeticError, np.linalg.LinAlgError):
            if self.propagation != "auto":
                raise
            return None

    def structured_action(self, X, time, adjoint=False, source=None):
        if not self._structured:
            return None
        if self.propagation == "raw" or (
            self.propagation == "auto"
            and self.log.dim**2 * 8 > self._auto_matrix_budget
        ):
            return self._raw_exponential(X, time, adjoint, source)
        if self.propagation in ("krylov", "matrix_free_krylov"):
            from ..numerics.structured_exponential import krylov_action

            return krylov_action(
                self._canonical_backend, time, X, source, adjoint=adjoint
            )
        columns = X.reshape(1, self.size, -1)
        forcing = None if source is None else source.reshape(1, self.size, -1)
        y = self.contour_components(columns, time, sources=forcing, adjoint=adjoint)
        return None if y is None else y.reshape(X.shape)

    def exponential(self, X, time, adjoint=False):
        if not np.isfinite(time) or time < 0:
            raise ValueError("Nonnegative finite duration required")
        y = self.structured_action(X, time, adjoint)
        if y is not None:
            return y
        op = self.G.operator()
        return expm_multiply(
            time * (op.T if adjoint else op), X, traceA=time * self.G.trace
        )

    def evolve(self, X, t):
        if t < 0:
            raise ValueError("Negative interval")
        if t == 0:
            return X.copy()
        # Small stiff killed-domain matrices are cheaper via dense Pade exponential.
        # Beyond this memory budget remain matrix-free.
        if self.size <= 600 and hasattr(self.log, "lo"):
            from scipy.linalg import expm

            A = self.G.dense()
            return (expm(t * A) @ X.ravel(order="F")).reshape(self.shape, order="F")
        return self.exponential(X.ravel(order="F"), t).reshape(self.shape, order="F")


@dataclass
class BoundedState:
    coefficients: np.ndarray
    left: float
    right: float


class EventSolver:
    """Bounded claim solver. Early exercise and monitoring use explicit event dates."""

    def __init__(
        self,
        engine,
        log_modes=20,
        log_scale=6.0,
        jump_nodes=48,
        quad_nodes=120,
        anchor_width=0.15,
        extent=None,
        stock=False,
        return_weight=1.0,
        jump_method="real",
        propagation="auto",
    ):
        if anchor_width <= 0 or quad_nodes < 8:
            raise ValueError("Invalid event quadrature")
        self.engine = engine
        self.log = LogLaguerre(log_modes, log_scale, jump_method)
        self.generator = RealGenerator(
            engine,
            self.log,
            stock=stock,
            jump_nodes=jump_nodes,
            return_weight=return_weight,
            propagation=propagation,
        )
        self.width = anchor_width
        self.nodes = quad_nodes
        self.extent = extent or max(4.0, (4 * log_modes + 20) / log_scale)
        if self.extent <= 0:
            raise ValueError("Positive quadrature extent required")
        self._grid = []
        self._variance_nodes = []
        for b in engine.bases:
            x, w = roots_genlaguerre(max(b.n + 3, 2 * b.n), b.k - 1)
            self._grid.append((b.values(b.s * x), w * np.exp(-gammaln(b.k))))
            self._variance_nodes.append(b.s * x)
        self._cache = {}

    def anchor(self, x, left, right):
        return left + (right - left) * ndtr(np.asarray(x) / self.width)

    def quadrature(self, breaks=()):
        edges = sorted(
            set(
                [-self.extent, 0.0, self.extent]
                + [float(t) for t in breaks if -self.extent < t < self.extent]
            )
        )
        return tuple(
            array.copy() for array in self.log.split_quadrature(self.nodes, edges)
        )

    def terminal(self, fun, left, right, breaks=()):
        x, w, L = self.quadrature(breaks)
        f = L @ (w * (fun(x) - self.anchor(x, left, right)))
        return BoundedState(self.generator.one[:, :, None] * f, left, right)

    def terminal_state(self, fun, left, right, breaks=()):
        """Project a bounded payoff depending on all three state coordinates.
        fun(v1_grid, v2_grid, x_grid) returns tensor of payoff samples.
        """
        x, w, L = self.quadrature(breaks)
        A, wa = self._grid[0]
        B, wb = self._grid[1]
        v1 = self._variance_nodes[0]
        v2 = self._variance_nodes[1]
        val = np.broadcast_to(
            fun(v1[:, None, None], v2[None, :, None], x[None, None, :])
            - self.anchor(x, left, right),
            (len(v1), len(v2), len(x)),
        )
        if not np.isfinite(val).all():
            raise ValueError("Nonfinite terminal payoff")
        X = np.einsum("ia,jb,kc,abc,a,b,c->ijk", A, B, L, val, wa, wb, w, optimize=True)
        return BoundedState(X, left, right)

    def event_projection(self, s, transform, left, right, breaks=()):
        """General bounded state-dependent event acting on continuation values."""
        x, w, L = self.quadrature(breaks)
        A, wa = self._grid[0]
        B, wb = self._grid[1]
        v1, v2 = self._variance_nodes
        val = np.einsum(
            "ia,jb,kc,ijk->abc", A, B, L, s.coefficients, optimize=True
        ) + self.anchor(x, s.left, s.right)
        y = np.asarray(
            transform(v1[:, None, None], v2[None, :, None], x[None, None, :], val),
            float,
        )
        y = np.broadcast_to(y, val.shape)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite event payoff")
        # Project only increment relative to continuation; identity event is exact.
        change = y - val + self.anchor(x, s.left, s.right) - self.anchor(x, left, right)
        X = s.coefficients + np.einsum(
            "ia,jb,kc,abc,a,b,c->ijk", A, B, L, change, wa, wb, w, optimize=True
        )
        return BoundedState(X, left, right)

    def source(self, left, right):
        if left == right:
            return np.zeros(self.generator.shape)
        x, w, L = self.quadrature()
        a = self.width
        g = self.generator
        P = self.engine.params
        d1 = (right - left) * np.exp(-0.5 * (x / a) ** 2) / (a * np.sqrt(2 * np.pi))
        d2 = -x / a**2 * d1
        rw = g.return_weight
        jump = (right - left) * (
            ndtr((x + rw * g.mu) / np.hypot(a, rw * P.sigma_j)) - ndtr(x / a)
        )
        cash = L @ (w * (rw * g.drift * d1 + g.lam * jump))
        diff = L @ (w * (rw**2 * d2 + (-1 + 2 * g.stock) * rw * d1))
        return g.one[:, :, None] * cash + 0.5 * g.var[:, :, None] * diff

    def propagate(self, s, t):
        if t < 0:
            raise ValueError("Negative interval")
        if t == 0:
            return s
        f = self.source(s.left, s.right).ravel(order="F")
        initial = s.coefficients.ravel(order="F")
        y = self.generator.structured_action(initial, t, source=f)
        if y is None:
            G = self.generator.G
            y = expm_multiply(
                t * G.affine_operator(f), np.r_[initial, 1.0], traceA=t * G.trace
            )[:-1]
        discount = np.exp(-self.generator.discount * t)
        return BoundedState(
            discount * y.reshape(self.generator.shape, order="F"),
            discount * s.left,
            discount * s.right,
        )

    def propagate_many(self, states, t):
        """Batched matrix-free propagation of bounded states with different tails."""
        if t < 0:
            raise ValueError("Negative interval")
        if t == 0:
            return list(states)
        if not states:
            return []
        f = self.source(0.0, 1.0).ravel(order="F")
        x = np.column_stack(
            [np.r_[s.coefficients.ravel(order="F"), s.right - s.left] for s in states]
        )
        y = self.generator.structured_action(x[:-1], t, source=f[:, None] * x[-1])
        if y is None:
            G = self.generator.G
            y = expm_multiply(t * G.affine_operator(f), x, traceA=t * G.trace)[:-1]
        disc = np.exp(-self.generator.discount * t)
        return [
            BoundedState(
                disc * y[:, j].reshape(self.generator.shape, order="F"),
                disc * s.left,
                disc * s.right,
            )
            for j, s in enumerate(states)
        ]

    def mask(self, s, lower=None, upper=None):
        breaks = [x for x in (lower, upper) if x is not None]
        x, w, L = self.quadrature(breaks)
        inside = (x > lower if lower is not None else np.ones(x.shape, bool)) & (
            x < upper if upper is not None else np.ones(x.shape, bool)
        )
        left = s.left if lower is None else 0.0
        right = s.right if upper is None else 0.0
        B = (L * (w * inside)) @ L.T
        f = L @ (
            w * (inside * self.anchor(x, s.left, s.right) - self.anchor(x, left, right))
        )
        return BoundedState(
            np.einsum("kl,ijl->ijk", B, s.coefficients)
            + self.generator.one[:, :, None] * f,
            left,
            right,
        )

    def exercise(self, s, fun, left, right):
        x, w, L = self.quadrature()
        A, wa = self._grid[0]
        B, wb = self._grid[1]
        left = max(left, s.left)
        right = max(right, s.right)
        val = np.einsum(
            "ia,jb,kc,ijk->abc", A, B, L, s.coefficients, optimize=True
        ) + self.anchor(x, s.left, s.right)
        # Project only the exercise increment; avoids reprojecting continuation itself.
        change = (
            np.maximum(fun(x) - val, 0.0)
            + self.anchor(x, s.left, s.right)
            - self.anchor(x, left, right)
        )
        y = s.coefficients + np.einsum(
            "ia,jb,kc,abc,a,b,c->ijk", A, B, L, change, wa, wb, w, optimize=True
        )
        return BoundedState(y, left, right)

    def value(self, s, x, v):
        a, b = self.engine.evaluation(state(v))
        return float(
            self.anchor(x, s.left, s.right)
            + np.einsum("i,j,k,ijk", a, b, self.log.values(x), s.coefficients)
        )
