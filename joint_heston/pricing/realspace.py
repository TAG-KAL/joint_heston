"""Direct Laguerre generator and bounded-payoff event propagation.
Cash and stock numeraires permit bounded vanilla/digital payoffs. Discrete events
are projected with split real-space quadrature. No Fourier inversion.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import gammaln, ndtr, roots_genlaguerre, roots_legendre

from ..direct import LogLaguerre, Tensor3
from ..model import Arguments, state


class RealGenerator:
    def __init__(
        self, engine, log, measure="Q", stock=False, jump_nodes=48, return_weight=1.0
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
        self.engine = engine
        self.log = log
        self.measure = measure
        self.stock = stock
        self.jump_nodes = jump_nodes
        self.return_weight = return_weight
        P = engine.params
        a, b = engine.bases
        I, J, K = np.eye(a.n), np.eye(b.n), np.eye(log.dim)
        D, H = return_weight * log.D1, return_weight**2 * log.D2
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
        # Physical convention omits cross term in log drift. Share measure adds full covariance.
        vterms = [
            (
                q,
                (
                    A,
                    B,
                    H + (-1 + 2 * stock) * D
                    if measure == "Q"
                    else H - D
                    if i < 2
                    else H,
                ),
            )
            for i, (q, A, B) in enumerate(self.var_terms)
        ]
        self.G = Tensor3(
            (a.n, b.n, log.dim),
            [
                (1, (G[0].real, J, K)),
                (1, (I, G[1].real, K)),
                (d12, (a.P, b.P, K)),
                (self.drift, (I, J, D)),
                (
                    self.lam,
                    (
                        I,
                        J,
                        (
                            log.gaussian_jump(
                                return_weight * self.mu,
                                return_weight * P.sigma_j,
                                jump_nodes,
                            )
                            - K
                            if return_weight != 0
                            else np.zeros_like(K)
                        ),
                    ),
                ),
            ]
            + vterms
            + [(q, (A, B, D + stock * K)) for q, A, B in cross],
        )
        self.one = np.outer(I[:, 0], J[:, 0])
        self.var = (
            np.outer(va[:, 0], J[:, 0])
            + np.outer(I[:, 0], vb[:, 0])
            + 2 * P.a * np.outer(a.R[:, 0], b.R[:, 0])
        )

    def evolve(self, X, t):
        if t < 0:
            raise ValueError("Negative interval")
        if t == 0:
            return X.copy()
        # Small stiff killed-domain matrices are cheaper via dense Pade exponential.
        # Beyond this memory budget remain matrix-free.
        if self.G.size <= 600 and hasattr(self.log, "lo"):
            from scipy.linalg import expm

            A = sum(
                (q * np.kron(c, np.kron(b, a)) for q, (a, b, c) in self.G.terms),
                np.zeros((self.G.size,) * 2),
            )
            return (expm(t * A) @ X.ravel(order="F")).reshape(self.G.shape, order="F")
        return expm_multiply(
            t * self.G.linear(), X.ravel(order="F"), traceA=t * self.G.trace
        ).reshape(self.G.shape, order="F")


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
    ):
        if anchor_width <= 0 or quad_nodes < 8:
            raise ValueError("Invalid event quadrature")
        self.engine = engine
        self.log = LogLaguerre(log_modes, log_scale)
        self.generator = RealGenerator(
            engine,
            self.log,
            stock=stock,
            jump_nodes=jump_nodes,
            return_weight=return_weight,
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
        nodes, weights = roots_legendre(self.nodes)
        edges = sorted(
            set(
                [-self.extent, 0.0, self.extent]
                + [float(t) for t in breaks if -self.extent < t < self.extent]
            )
        )
        xs = []
        ws = []
        for a, b in itertools.pairwise(edges):
            xs.extend((a + b) / 2 + (b - a) / 2 * nodes)
            ws.extend((b - a) / 2 * weights)
        x = np.asarray(xs)
        w = np.asarray(ws)
        L = np.column_stack([self.log.values(t) for t in x])
        return x, w, L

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
            return np.zeros(self.generator.G.shape)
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
        G = self.generator.G
        f = self.source(s.left, s.right).ravel(order="F")
        n = G.size

        def mv(x):
            x = x.ravel()
            return np.r_[G.action(x[:-1]) + f * x[-1], 0.0]

        def rmv(x):
            x = x.ravel()
            return np.r_[G.action(x[:-1], True), f @ x[:-1]]

        op = LinearOperator((n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float)
        discount = np.exp(-self.generator.discount * t)
        y = expm_multiply(
            t * op, np.r_[s.coefficients.ravel(order="F"), 1.0], traceA=t * G.trace
        )[:-1]
        return BoundedState(
            discount * y.reshape(G.shape, order="F"),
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
        G = self.generator.G
        n = G.size
        f = self.source(0.0, 1.0).ravel(order="F")

        def action(X, adj=False):
            X = np.asarray(X)
            isvector = X.ndim == 1
            X = X.reshape(n + 1, -1)
            Y = np.zeros_like(X)
            U = X[:-1].reshape(G.shape + (X.shape[1],), order="F")
            V = np.zeros_like(U)
            for q, abc in G.terms:
                Z = U
                for axis, A in enumerate(abc):
                    Z = np.moveaxis(
                        np.tensordot(A.T if adj else A, Z, axes=(1, axis)), 0, axis
                    )
                V += q * Z
            Y[:-1] = V.reshape(n, -1, order="F")
            if adj:
                Y[-1] = f @ X[:-1]
            else:
                Y[:-1] += f[:, None] * X[-1]
            return Y.ravel() if isvector else Y

        op = LinearOperator(
            (n + 1, n + 1),
            matvec=action,
            rmatvec=lambda x: action(x, True),
            matmat=action,
            rmatmat=lambda x: action(x, True),
            dtype=float,
        )
        x = np.column_stack(
            [np.r_[s.coefficients.ravel(order="F"), s.right - s.left] for s in states]
        )
        y = expm_multiply(t * op, x, traceA=t * G.trace)
        disc = np.exp(-self.generator.discount * t)
        return [
            BoundedState(
                disc * y[:-1, j].reshape(G.shape, order="F"),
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
