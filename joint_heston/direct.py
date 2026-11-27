"""Real-space European valuation with two-sided Laguerre functions.

Undiscounted normalized put = smooth anchor + propagated localized generator defect.
No Fourier inversion, price moments beyond the first, or exponential damping.
Finite Galerkin approximation; refinements are diagnostics, not error certificates.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import (
    eval_laguerre,
    log_ndtr,
    ndtr,
    roots_hermitenorm,
    roots_laguerre,
    roots_legendre,
)

from .admissibility import boundary
from .model import Arguments, state


def intrinsic(x):
    return -np.expm1(np.minimum(x, 0.0))


@dataclass
class LogLaguerre:
    n: int
    scale: float = 8.0

    def __post_init__(self):
        if self.n < 2 or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid log basis")
        n = self.n
        s = self.scale
        # Positive half first, negative half second. Continuous H1 trial functions.
        self.T = null_space(np.r_[np.ones(n), -np.ones(n)][None, :])
        D = -s * (np.triu(np.ones((n, n)), 1) + 0.5 * np.eye(n))
        self.raw_D = np.block([[D, np.zeros_like(D)], [np.zeros_like(D), -D]])
        self.D1 = self.T.T @ self.raw_D @ self.T
        self.D2 = -(self.raw_D @ self.T).T @ (self.raw_D @ self.T)
        self.dim = 2 * n - 1
        self.delta = (
            self.T.T @ np.r_[np.full(n, np.sqrt(s) / 2), np.full(n, np.sqrt(s) / 2)]
        )
        a = 1 + s / 2
        self.put_d1 = (
            self.T.T
            @ np.r_[np.zeros(n), -np.sqrt(s) / a * ((a - s) / a) ** np.arange(n)]
        )

    def polys(self, t):
        return eval_laguerre(np.arange(self.n)[:, None], np.asarray(t)[None, :])

    def values(self, x):
        x = float(x)
        f = (
            np.sqrt(self.scale)
            * np.exp(-self.scale * abs(x) / 2)
            * self.polys([self.scale * abs(x)])[:, 0]
        )
        return self.T.T @ (
            np.r_[f, np.zeros(self.n)] if x >= 0 else np.r_[np.zeros(self.n), f]
        )

    def raw_translate(self, y):
        """Projected translation on the two discontinuous half-line spaces."""
        n = self.n
        s = self.scale
        h = s * abs(y)
        if h == 0:
            return np.eye(2 * n)
        if y < 0:
            return self.raw_translate(-y).T
        t, w = roots_laguerre(n)
        L = self.polys(t)
        Lh = self.polys(t + h)
        fac = np.exp(-h / 2)
        pp = fac * (L * w) @ Lh.T
        nn = fac * (Lh * w) @ L.T
        g, wg = roots_legendre(n)
        u = h * (g + 1) / 2
        wg = wg * h / 2
        np_ = fac * (self.polys(u) * wg) @ self.polys(h - u).T
        return np.block([[pp, np.zeros((n, n))], [np_, nn]])

    def translate(self, y):
        """Exact finite projection of f(x+y), up to polynomial quadrature roundoff."""
        return self.T.T @ self.raw_translate(y) @ self.T

    def translate_derivative(self, y):
        """Derivative of translated continuous trial functions; no boundary delta.
        Apply the derivative in the unprojected half-line basis before translation.
        """
        return self.T.T @ self.raw_translate(y) @ self.raw_D @ self.T

    def gaussian_jump_direction(self, mu, sigma, dmu, dsigma, nodes=48):
        y, w = roots_hermitenorm(nodes)
        out = np.zeros((self.dim, self.dim))
        for g, wt in zip(y, w / np.sqrt(2 * np.pi)):
            out += wt * (dmu + dsigma * g) * self.translate_derivative(mu + sigma * g)
        return out

    def gaussian_jump(self, mu, sigma, nodes=48):
        y, w = roots_hermitenorm(nodes)
        out = np.zeros((self.dim, self.dim))
        for t, wt in zip(mu + sigma * y, w / np.sqrt(2 * np.pi)):
            out += wt * self.translate(t)
        return out

    def project_function(self, func, nodes=100):
        t, w = roots_laguerre(nodes)
        x = 2 * t / self.scale
        L = self.polys(2 * t)
        c = np.r_[(L * w) @ func(x), (L * w) @ func(-x)] * 2 / np.sqrt(self.scale)
        return self.T.T @ c

    def put_jump(self, mu, sigma, nodes=100):
        """Project E[g(x+Y)]-g(x) analytically in Y, quadrature in x."""
        t, w = roots_laguerre(nodes)
        x = 2 * t / self.scale
        L = self.polys(2 * t)

        def defect(z):
            a = (-z - mu) / sigma
            eg = ndtr(a) - np.exp(z + mu + sigma * sigma / 2 + log_ndtr(a - sigma))
            return eg - intrinsic(z)

        c = np.r_[(L * w) @ defect(x), (L * w) @ defect(-x)] * 2 / np.sqrt(self.scale)
        return self.T.T @ c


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

    def __init__(self, shape, terms):
        self.shape = shape
        self.terms = [
            (q, tuple(np.asarray(a, float) for a in abc)) for q, abc in terms if q != 0
        ]
        self.size = int(np.prod(shape))
        self.trace = sum(
            q * np.prod([np.trace(a) for a in abc]) for q, abc in self.terms
        )

    def action(self, x, adjoint=False):
        X = x.reshape(self.shape, order="F")
        Y = np.zeros_like(X)
        for q, abc in self.terms:
            Z = X
            for axis, A in enumerate(abc):
                if adjoint:
                    A = A.T
                Z = np.moveaxis(np.tensordot(A, Z, axes=(1, axis)), 0, axis)
            Y += q * Z
        return Y.ravel(order="F")

    def batch_action(self, x, adjoint=False):
        """Vectorized multiple-RHS Kronecker contractions; F ordering per RHS.
        Avoid Python loops over basis vectors in return kernels and norm estimates.
        """
        x = np.asarray(x)
        X = x.reshape(self.shape + (x.shape[1],), order="F")
        Y = np.zeros_like(X)
        for q, abc in self.terms:
            Z = X
            for axis, A in enumerate(abc):
                Z = np.moveaxis(
                    np.tensordot(A.T if adjoint else A, Z, axes=(1, axis)), 0, axis
                )
            Y += q * Z
        return Y.reshape(self.size, x.shape[1], order="F")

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
    variance_modes: int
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
    ):
        self.engine = engine
        self.params = P = engine.params
        self.log = log = LogLaguerre(log_modes, log_scale)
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
        a, b = engine.bases
        I, J, K = np.eye(a.n), np.eye(b.n), np.eye(log.dim)
        D = log.D1
        D2 = log.D2
        H = D2 - D
        _, (_, _, _, G) = engine.operators(Arguments(omega=1))
        sig = P.arr("sigma")
        eta = P.arr("eta")
        d12 = P.b * sig.prod()
        va = a.s * a.J
        vb = b.s * b.J
        self.jump = log.gaussian_jump(P.mu_j_q, P.sigma_j, jump_nodes) - K
        terms = [
            (1, (G[0].real, J, K)),
            (1, (I, G[1].real, K)),
            (d12, (a.P, b.P, K)),
            (P.r - P.q - P.chi_q, (I, J, D)),
            (P.lambda_q, (I, J, self.jump)),
            (0.5, (va, J, H)),
            (0.5, (I, vb, H)),
            (P.a, (a.R, b.R, H)),
            (eta[0], (a.T, J, D)),
            (eta[1], (I, b.T, D)),
            (P.c21 * sig[0], (a.P, b.R, D)),
            (P.c12 * sig[1], (a.R, b.P, D)),
        ]
        self.G = Tensor3((a.n, b.n, log.dim), terms)
        e1 = I[:, 0]
        e2 = J[:, 0]
        one = np.outer(e1, e2)
        V = (
            np.outer(va[:, 0], e2)
            + np.outer(e1, vb[:, 0])
            + 2 * P.a * np.outer(a.R[:, 0], b.R[:, 0])
        )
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

    def propagate(self, tau):
        if not np.isfinite(tau) or tau < 0:
            raise ValueError("Invalid duration")
        if tau in self._cache:
            return self._cache[tau]
        n = self.G.size
        F = self.source
        A = self.G
        if tau == 0:
            return self.initial.reshape(A.shape, order="F").copy()

        def mv(x):
            x = x.ravel()
            return np.r_[A.action(x[:-1]) + F * x[-1], 0.0]

        def rmv(x):
            x = x.ravel()
            return np.r_[A.action(x[:-1], True), F @ x[:-1]]

        op = LinearOperator((n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float)
        y = expm_multiply(tau * op, np.r_[self.initial, 1.0], traceA=tau * A.trace)[
            :-1
        ].reshape(A.shape, order="F")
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
                self.engine.n,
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
        return DirectResult(float(value), self.log.n, self.engine.n, self.jump_nodes)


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
