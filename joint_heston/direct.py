"""Real-space European valuation with two-sided Laguerre functions.

Undiscounted normalized put = smooth anchor + propagated localized generator defect.
No Fourier inversion, price moments beyond the first, or exponential damping.
Finite Galerkin approximation; refinements are diagnostics, not error certificates.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import (
    eval_laguerre,
    log_ndtr,
    ndtr,
    roots_laguerre,
    roots_legendre,
)

from .admissibility import boundary
from .model import state
from .spectral.log_algebra import (
    ContinuousLaguerre,
    LaguerreTranslation,
    gaussian_hermite_rule,
    gaussian_mark_powers,
    gaussian_sequences,
    laguerre_functions,
    shared_basis_property,
)


def intrinsic(x):
    return -np.expm1(np.minimum(x, 0.0))


@dataclass
class LogLaguerre(ContinuousLaguerre):
    n: int
    scale: float = 8.0
    jump_method: str = "real"

    def __post_init__(self):
        if self.n < 2 or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid log basis")
        if self.jump_method not in ("hermite", "real", "fft", "banded"):
            raise ValueError("Unknown Gaussian jump method")
        self.dim = 2 * self.n - 1
        self._jump_moments = {}

    @shared_basis_property
    def delta(self):
        return self.restrict(np.full(2 * self.n, np.sqrt(self.scale) / 2))

    @shared_basis_property
    def put_d1(self):
        n, s = self.n, self.scale
        a = 1 + s / 2
        return self.restrict(
            np.r_[np.zeros(n), -np.sqrt(s) / a * ((a - s) / a) ** np.arange(n)]
        )

    def polys(self, t):
        return eval_laguerre(np.arange(self.n)[:, None], np.asarray(t)[None, :])

    def values(self, x):
        x = float(x)
        a = self.scale * abs(x)
        if a > 1000:
            f = np.sqrt(self.scale) * laguerre_functions(self.n, a)
        else:
            f = np.sqrt(self.scale) * np.exp(-a / 2) * self.polys([a])[:, 0]
        return self.restrict(
            np.r_[f, np.zeros(self.n)] if x >= 0 else np.r_[np.zeros(self.n), f]
        )

    def translation_operator(self, y):
        c = laguerre_functions(2 * self.n, self.scale * abs(y))
        zero = np.zeros_like(c)
        return LaguerreTranslation(self, c if y >= 0 else zero, zero if y >= 0 else c)

    def raw_translate(self, y):
        return self.translation_operator(y).raw_matrix()

    def translate(self, y):
        return self.translation_operator(y).matrix

    def gaussian_operator(self, mu, sigma, nodes=48):
        if sigma == 0:
            return self.translation_operator(mu)
        if self.jump_method != "hermite":
            pos, neg = gaussian_sequences(
                self.n, self.scale, mu, sigma, self.jump_method, derivatives=False
            )
            return LaguerreTranslation(self, pos[:, 0], neg[:, 0])
        z, w = gaussian_hermite_rule(nodes)
        y = mu + sigma * z
        c = laguerre_functions(2 * self.n, self.scale * abs(y))
        return LaguerreTranslation(
            self, c[:, y >= 0] @ w[y >= 0], c[:, y < 0] @ w[y < 0]
        )

    def translate_derivative(self, y):
        """Derivative of translated continuous trial functions; no boundary delta.
        Apply the derivative in the unprojected half-line basis before translation.
        """
        return self.project_matrix(
            self.raw_derivative(self.raw_translate(y).T, transpose=True).T
        )

    def gaussian_jump_direction(self, mu, sigma, dmu, dsigma, nodes=48):
        if dmu == 0 and dsigma == 0:
            return np.zeros((self.dim, self.dim))
        _, D, Dz = self.gaussian_moments(mu, sigma, nodes, order=1)
        return dmu * D + dsigma * Dz

    def _mark_matrices(self, pos, neg, order=2):
        """Differentiate the projected translation under the Gaussian expectation.

        The mark columns carry weights 1, Z and Z². Integration by parts on
        continuous trial functions gives J''(y) = -(D T).T @ T_y @ (D T).
        First order needs only the value and the first two mark columns.
        """
        moments = np.empty((3 * order, self.dim, self.dim))
        for j in range(1 + order):
            raw = LaguerreTranslation(self, pos[:, j], neg[:, j]).raw_matrix()
            if j == 0:
                moments[0] = self.project_matrix(raw)
            first = self.raw_derivative(raw.T, transpose=True).T
            if j < 2:
                moments[j + 1] = self.project_matrix(first)
            if order == 2:
                moments[j + 3] = -self.project_matrix(
                    self.raw_derivative(first, transpose=True)
                )
        return moments

    def _jump_key(self, mu, sigma, nodes):
        # Quadrature nodes only affect the Gauss-Hermite rule.
        hermite = self.jump_method == "hermite" or sigma == 0
        return (self.jump_method, float(mu), float(sigma), nodes if hermite else None)

    def gaussian_moments(self, mu, sigma, nodes, order=2):
        """Value and Gaussian (mu, sigma) derivative matrices of the jump law.

        order=2 returns value, mu, sigma, mu-mu, mu-sigma and sigma-sigma;
        order=1 returns only the first three.
        """
        if order not in (1, 2):
            raise ValueError("Gaussian moment order must be one or two")
        key = self._jump_key(mu, sigma, nodes)
        cached = self._jump_moments.get(key)
        if cached is not None and len(cached) >= 3 * order:
            return cached if order == 2 else cached[:3]
        if self.jump_method == "hermite" or sigma == 0:
            z, w = gaussian_hermite_rule(nodes)
            y = mu + sigma * z
            values = laguerre_functions(2 * self.n, self.scale * abs(y))
            powers = w[:, None] * np.stack((np.ones_like(z), z, z * z), axis=1)
            moments = self._mark_matrices(
                values[:, y >= 0] @ powers[y >= 0],
                values[:, y < 0] @ powers[y < 0],
                order,
            )
        elif 2 * self.n * self.scale * sigma < 1:
            # Below the scale resolved by the basis, 1/sigma exceeds the
            # Laguerre derivative scale. Project bounded mark moments before
            # differentiating to avoid cancellation of O(sigma^-2) scores.
            pos, neg = gaussian_sequences(
                self.n, self.scale, mu, sigma, self.jump_method, derivatives=False
            )
            p = gaussian_mark_powers(pos[:, 0], self.scale, mu, sigma)
            m = gaussian_mark_powers(neg[:, 0], self.scale, -mu, sigma)
            m[:, 1] *= -1
            moments = self._mark_matrices(p, m, order)
        else:
            pos, neg = gaussian_sequences(
                self.n, self.scale, mu, sigma, self.jump_method
            )
            moments = np.empty((3 * order, self.dim, self.dim))
            for j, (p, m) in enumerate(zip(pos.T[: 3 * order], neg.T)):
                moments[j] = LaguerreTranslation(self, p, m).matrix
        moments.setflags(write=False)
        if moments.nbytes > 32 * 1024**2:
            return moments
        self._jump_moments.pop(key, None)
        limit = min(4, (32 * 1024**2) // moments.nbytes)
        if len(self._jump_moments) >= limit:
            self._jump_moments.pop(next(iter(self._jump_moments)))
        self._jump_moments[key] = moments
        return moments

    def gaussian_jump(self, mu, sigma, nodes=48):
        cached = self._jump_moments.get(self._jump_key(mu, sigma, nodes))
        if cached is not None:
            return cached[0].copy()
        return self.gaussian_operator(mu, sigma, nodes).matrix

    def split_quadrature(self, nodes, edges):
        """Read-only split quadrature data on a finite log-price interval."""
        edges = tuple(edges)

        def build():
            t, w = roots_legendre(nodes)
            endpoints = np.asarray(edges)
            mid = (endpoints[1:] + endpoints[:-1]) / 2
            half = np.diff(endpoints) / 2
            x = (mid[:, None] + half[:, None] * t).ravel()
            weights = (half[:, None] * w).ravel()
            a = self.scale * np.abs(x)
            if np.any(a > 1000):
                values = np.sqrt(self.scale) * laguerre_functions(self.n, a)
            else:
                values = np.sqrt(self.scale) * np.exp(-a / 2) * self.polys(a)
            positive = x >= 0
            table = self.restrict(np.vstack((values * positive, values * ~positive)))
            return x, weights, table

        return self._tables.get(("split", nodes, edges), build)

    def _payoff_rule(self, nodes):
        def build():
            t, w = roots_laguerre(nodes)
            return 2 * t / self.scale, self.polys(2 * t) * w

        return self._tables.get(("half-line payoff", nodes), build)

    def project_function(self, func, nodes=100):
        x, basis = self._payoff_rule(nodes)
        x = x.copy()  # User payoff functions may modify their input.
        c = np.r_[basis @ func(x), basis @ func(-x)] * 2 / np.sqrt(self.scale)
        return self.restrict(c)

    def put_jump(self, mu, sigma, nodes=100):
        """Project E[g(x+Y)]-g(x) analytically in Y, quadrature in x."""
        x, basis = self._payoff_rule(nodes)

        def defect(z):
            a = (-z - mu) / sigma
            eg = ndtr(a) - np.exp(z + mu + sigma * sigma / 2 + log_ndtr(a - sigma))
            return eg - intrinsic(z)

        c = np.r_[basis @ defect(x), basis @ defect(-x)] * 2 / np.sqrt(self.scale)
        return self.restrict(c)


def gaussian_put(x, mu, sigma):
    """E[(1-exp(x+Y))^+] for Gaussian Y, evaluated without positive-tail overflow."""
    x = np.asarray(x)
    a = (-x - mu) / sigma
    return ndtr(a) - np.exp(x + mu + sigma * sigma / 2 + log_ndtr(a - sigma))


def gaussian_put_d1(x, mu, sigma):
    x = np.asarray(x)
    a = (-x - mu) / sigma
    return -np.exp(x + mu + sigma * sigma / 2 + log_ndtr(a - sigma))


class Tensor3:
    """Real sum of three-factor Kronecker actions, F ordering."""

    dense_limit = 384

    def __init__(self, shape, terms):
        self.shape = shape
        self.terms = []
        self.size = int(np.prod(shape))
        groups = {}
        identities = [np.eye(n) for n in shape]
        for q, factors in terms:
            if q == 0:
                continue
            A, B, C = (np.asarray(a, float) for a in factors)
            if not all(np.any(a) for a in (A, B, C)):
                continue
            self.terms.append((q, (A, B, C)))
            # Equal-valued factors also occur as independent arrays in Taylor jets.
            _, by_second = groups.setdefault(C.tobytes(), (C, {}))
            _, first = by_second.setdefault(B.tobytes(), (B, []))
            first.append((q, A))
        self.groups = []
        for C, by_second in groups.values():
            variance = []
            for B, first in by_second.values():
                A = sum(q * a for q, a in first)
                if np.any(A):
                    # Pull scalar identities out of either variance contraction.
                    scale = 1.0
                    if np.array_equal(A, A[0, 0] * identities[0]):
                        scale, A = A[0, 0], None
                    if np.array_equal(B, identities[1]):
                        B = None
                    variance.append((scale, A, B))
            if variance:
                packed = None
                # For a small variance plane combine the group into one BLAS
                # multiply. Memory is bounded at 64 x 64 doubles per group.
                if (
                    self.size > self.dense_limit
                    and shape[0] * shape[1] <= 64
                    and len(variance) > 1
                ):
                    packed = sum(
                        scale
                        * np.kron(
                            identities[1] if B is None else B,
                            identities[0] if A is None else A,
                        )
                        for scale, A, B in variance
                    )
                self.groups.append(
                    (None if np.array_equal(C, identities[2]) else C, variance, packed)
                )
        self.trace = sum(
            q * np.prod([np.trace(a) for a in abc]) for q, abc in self.terms
        )
        self._dense = None

    def dense(self):
        return sum(
            (q * np.kron(c, np.kron(b, a)) for q, (a, b, c) in self.terms),
            np.zeros((self.size, self.size)),
        )

    def operator(self):
        if self.size > self.dense_limit:
            return self.linear()
        if self._dense is None:
            self._dense = self.dense()
            self._dense.setflags(write=False)
        return self._dense

    def action(self, x, adjoint=False):
        return self.batch_action(np.asarray(x).reshape(self.size, 1), adjoint)[:, 0]

    def batch_action(self, x, adjoint=False):
        # Each RHS is column-major in (a,b,log). Keep variance adjacent for BLAS.
        x = np.asarray(x)
        if x.shape[1] == 0:
            return np.empty((self.size, 0), dtype=np.result_type(x, float))
        X = np.ascontiguousarray(x.T, dtype=np.result_type(x, float)).reshape(
            (-1, *self.shape[::-1])
        )
        Y = np.zeros_like(X)
        for C, variance, packed in self.groups:
            if packed is not None:
                rows = X.reshape(-1, packed.shape[0])
                partial = (rows @ (packed if adjoint else packed.T)).reshape(X.shape)
            else:
                partial = None
                for scale, A, B in variance:
                    Z = X if A is None else X @ (A if adjoint else A.T)
                    if B is not None:
                        Z = (B.T if adjoint else B) @ Z
                    if scale != 1:
                        Z = scale * Z
                    if partial is None:
                        partial = Z.copy() if Z is X and len(variance) > 1 else Z
                    else:
                        partial += Z
            if C is None:
                Y += partial
            else:
                flat = partial.reshape(len(X), self.shape[2], -1)
                Y += ((C.T if adjoint else C) @ flat).reshape(Y.shape)
        return Y.reshape(len(X), self.size).T

    def affine_operator(self, source, dense=None):
        """Append one constant coordinate to carry an inhomogeneous source."""
        n = self.size
        if dense is None:
            dense = n <= self.dense_limit
        if dense:
            op = np.zeros((n + 1, n + 1))
            op[:n, :n] = self.operator() if n <= self.dense_limit else self.dense()
            op[:n, n] = source
            return op

        def action(x, adj=False):
            X = np.asarray(x).reshape(n + 1, -1)
            Y = np.zeros_like(X, dtype=np.result_type(X, float))
            Y[:-1] = self.batch_action(X[:-1], adj)
            if adj:
                Y[-1] = source @ X[:-1]
            else:
                Y[:-1] += source[:, None] * X[-1]
            return Y.reshape(x.shape)

        return LinearOperator(
            (n + 1, n + 1),
            matvec=action,
            matmat=action,
            rmatvec=lambda x: action(x, True),
            rmatmat=lambda x: action(x, True),
            dtype=float,
        )

    def linear(self):
        return LinearOperator(
            (self.size, self.size),
            matvec=self.action,
            rmatvec=lambda x: self.action(x, True),
            matmat=self.batch_action,
            rmatmat=lambda x: self.batch_action(x, True),
            dtype=float,
        )


@dataclass(frozen=True)
class DirectResult:
    value: float
    log_modes_per_half: int
    variance_modes: int | tuple[int, int]
    jump_nodes: int
    note: str = (
        "Finite real-space Galerkin estimate; continuum and positivity not certified."
    )


class DirectEuropean:
    """One propagation per maturity and model, reusable across all strikes and spots."""

    def __init__(
        self,
        engine,
        log_modes=12,
        log_scale=8.0,
        jump_nodes=48,
        source_nodes=100,
        anchor_sigma=0.15,
        jump_method="real",
        propagation="taylor",
    ):
        self.engine = engine
        self.params = P = engine.params
        self.log = log = LogLaguerre(log_modes, log_scale, jump_method)
        self.jump_nodes = jump_nodes
        if not np.isfinite(anchor_sigma) or anchor_sigma < 0:
            raise ValueError("Invalid anchor smoothing")
        self.anchor_sigma = anchor_sigma
        self.anchor_mu = -(anchor_sigma**2) / 2
        self.anchor = (
            (lambda x: gaussian_put(x, self.anchor_mu, anchor_sigma))
            if anchor_sigma > 0
            else intrinsic
        )
        from .pricing.realspace import RealGenerator

        self.generator = RealGenerator(
            engine, log, jump_nodes=jump_nodes, propagation=propagation
        )
        one, V = self.generator.one, self.generator.var
        if anchor_sigma == 0:
            cash = (P.r - P.q - P.chi_q) * log.put_d1 + P.lambda_q * log.put_jump(
                P.mu_j_q, P.sigma_j, source_nodes
            )
            diffusion = log.delta
            initial = np.zeros(log.dim)
        else:
            mu = self.anchor_mu
            sa = anchor_sigma
            cash = log.project_function(
                lambda x: (
                    (P.r - P.q - P.chi_q) * gaussian_put_d1(x, mu, sa)
                    + P.lambda_q
                    * (
                        gaussian_put(x, mu + P.mu_j_q, np.hypot(sa, P.sigma_j))
                        - self.anchor(x)
                    )
                ),
                source_nodes,
            )
            diffusion = log.project_function(
                lambda x: (
                    np.exp(-0.5 * ((x + mu) / sa) ** 2) / (sa * np.sqrt(2 * np.pi))
                ),
                source_nodes,
            )
            initial = log.project_function(
                lambda x: intrinsic(x) - self.anchor(x), source_nodes
            )
        self.source = (
            one[:, :, None] * cash[None, None, :]
            + 0.5 * V[:, :, None] * diffusion[None, None, :]
        ).ravel(order="F")
        self.initial = (one[:, :, None] * initial[None, None, :]).ravel(order="F")
        self._cache = {}

    @property
    def G(self):
        return self.generator.G

    @G.setter
    def G(self, value):
        self.generator.G = value
        self._cache.clear()

    @cached_property
    def jump(self):
        return self.generator.jump_matrix - np.eye(self.log.dim)

    def propagate(self, tau):
        if not np.isfinite(tau) or tau < 0:
            raise ValueError("Invalid duration")
        if tau in self._cache:
            return self._cache[tau]
        F = self.source
        if tau == 0:
            return self.initial.reshape(self.generator.shape, order="F").copy()
        # The source is time-independent, so the affine semigroup continues
        # the nearest cached earlier maturity: total cost max(T), not sum(T).
        start = max((t for t in self._cache if t < tau), default=0.0)
        initial = self._cache[start].ravel(order="F") if start > 0 else self.initial
        step = tau - start
        y = self.generator.structured_action(initial, step, source=F)
        if y is None:
            A = self.G
            y = expm_multiply(
                step * A.affine_operator(F),
                np.r_[initial, 1.0],
                traceA=step * A.trace,
            )[:-1]
        y = y.reshape(self.generator.shape, order="F")
        self._cache[tau] = y
        return y

    def price(self, S, K, tau, v, kind="call"):
        if (
            min(S, K) <= 0
            or not np.isfinite([S, K]).all()
            or kind not in ("put", "call")
        ):
            raise ValueError("Invalid option inputs")
        v = state(v)
        P = self.params
        if not boundary(P) or (P.premium != 0 and v.sum() == 0):
            raise ValueError("Common Q measure not certified at state")
        x = np.log(S / K)
        if tau == 0:
            return DirectResult(
                float(max(S - K, 0) if kind == "call" else max(K - S, 0)),
                self.log.n,
                self.engine.cutoff,
                self.jump_nodes,
                "Exact terminal payoff",
            )
        a, b = self.engine.evaluation(v)
        y = self.propagate(tau)
        p = (
            K
            * np.exp(-P.r * tau)
            * (self.anchor(x) + np.einsum("i,j,k,ijk->", a, b, self.log.values(x), y))
        )
        value = (
            p if kind == "put" else p + S * np.exp(-P.q * tau) - K * np.exp(-P.r * tau)
        )
        return DirectResult(
            float(value), self.log.n, self.engine.cutoff, self.jump_nodes
        )


@dataclass(frozen=True)
class RefinementResult:
    values: tuple
    history: tuple
    status: str
    note: str = "Successive-grid differences are empirical diagnostics, not certified continuum error bounds."


def refine_surface(
    params,
    S,
    strikes,
    tau,
    v,
    levels=((6, 16), (8, 24), (12, 32)),
    log_scale=6.0,
    jump_nodes=64,
    source_nodes=128,
    atol=0.005,
    rtol=1e-4,
    kind="call",
):
    """Nested direct grids; return honest status and all prices/differences.

    All strikes in a level reuse a single real-space propagation. Joint changes in
    log and variance cutoffs can cancel; separately refine each for production.
    """
    from .engine import Engine

    strikes = tuple(strikes)
    history = []
    prev = None
    if not strikes or not levels or atol < 0 or rtol < 0:
        raise ValueError("Invalid refinement controls")
    for n, m in levels:
        d = DirectEuropean(Engine(params, n=n), m, log_scale, jump_nodes, source_nodes)
        values = np.array([d.price(S, K, tau, v, kind).value for K in strikes])
        diff = None if prev is None else float(np.max(np.abs(values - prev)))
        history.append(
            {
                "variance_modes": n,
                "log_modes_per_half": m,
                "values": tuple(values),
                "max_change": diff,
            }
        )
        if prev is not None and np.all(
            np.abs(values - prev) <= atol + rtol * np.abs(values)
        ):
            return RefinementResult(
                tuple(values), tuple(history), "REFINEMENT_TOLERANCE_MET"
            )
        prev = values
    return RefinementResult(tuple(values), tuple(history), "CONVERGENCE_UNVERIFIED")
