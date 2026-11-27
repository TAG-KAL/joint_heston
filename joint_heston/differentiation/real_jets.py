"""Shared second-order real-space generator, terminal-value and kernel jets.
Taylor components (base, y, x, xy) in natural or composed chart directions.
The actual finite Gaussian translation rule and moving Laguerre basis are
 differentiated, including moving evaluation points of measurement quadrature.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import ndtr

from .direct_second import jump_jet, propagate, tensor3
from .second_order import RING, BasisJet, Jet, diag, outer, parameters


class RealJet:
    def __init__(self, g, d, e, mixed=None):
        if g.return_weight != 1:
            raise NotImplementedError(
                "Weighted return jets require separate contract calculus"
            )
        P = g.engine.params
        self.g = g
        self.p = parameters(P, d, e, mixed)
        kp, k, s, rho, kq, aa, bb, c12, c21, lp, lq, sj, mu, m, sig, _pi, *_ = self.p
        n = g.engine.n
        log = g.log
        I, J, K = np.eye(n), np.eye(n), np.eye(log.dim)
        D, H = log.D1, log.D2
        stock = int(g.stock)
        q = g.measure == "Q"
        self.a, self.b = a, b = [BasisJet(k[i], s[i], n) for i in range(2)]
        eta = rho * sig
        chi = lq * ((mu + sj * sj / 2).exp() - 1)
        self.drift = drift = P.r - P.q - chi if q else m
        lam = lq if q else lp
        mu = mu if q else Jet(0.0)
        if stock:
            lam = lam * (mu + sj * sj / 2).exp()
            mu = mu + sj * sj
        self.lam, self.mu, self.sj = lam, mu, sj
        base = [
            -diag(np.arange(n)) * kp[i] + ((kp[i] - kq[i]) * B.T if q else 0)
            for i, B in enumerate((a, b))
        ]
        va = s[0] * a.J
        vb = s[1] * b.J
        Hd = H + (-1 + 2 * stock) * D
        Hc = Hd if q else H
        W = D + stock * K
        terms = [
            (1, (base[0], J, K)),
            (1, (I, base[1], K)),
            (bb * sig[0] * sig[1], (a.P, b.P, K)),
            (drift, (I, J, D)),
            (lam, (I, J, jump_jet(log, mu, sj, g.jump_nodes) - K)),
            (0.5, (va, J, Hd)),
            (0.5, (I, vb, Hd)),
            (aa, (a.R, b.R, Hc)),
            (eta[0], (a.T, J, W)),
            (eta[1], (I, b.T, W)),
            (c21 * sig[0], (a.P, b.R, W)),
            (c12 * sig[1], (a.R, b.P, W)),
        ]
        self.ops = tensor3(g.G.shape, terms)
        self.var = (
            outer(va[:, 0], J[:, 0])
            + outer(I[:, 0], vb[:, 0])
            + 2 * aa * outer(a.R[:, 0], b.R[:, 0])
        )
        self.one = np.outer(I[:, 0], J[:, 0])

    def source(self, s, left, right):
        x, w, L = s.quadrature()
        width = s.width
        stock = int(self.g.stock)
        d1 = (
            (right - left)
            * np.exp(-0.5 * (x / width) ** 2)
            / (width * np.sqrt(2 * np.pi))
        )
        d2 = -x / width**2 * d1
        z = (x + self.mu) / (width**2 + self.sj * self.sj).sqrt()
        pdf = lambda v: np.exp(-0.5 * v * v) / np.sqrt(2 * np.pi)
        jump = (right - left) * (
            z.fun(ndtr, pdf, lambda v: -v * pdf(v)) - ndtr(x / width)
        )
        cash = L @ (w * (self.drift * d1 + self.lam * jump))
        diff = L @ (w * (d2 + (-1 + 2 * stock) * d1))
        return self.one[:, :, None] * cash + 0.5 * self.var[:, :, None] * diff

    def kernel(self, t):
        n = self.g.engine.n**2
        X = np.kron(self.g.log.values(0.0)[:, None], np.eye(n))
        Y = batch_action(self.ops, X, t)
        return Jet.pack([a.reshape(n, self.g.log.dim, n, order="F") for a in Y.a])

    def european_coefficients(self, s, o, fun, left, right):
        F = self.source(s, left, right)
        return propagate(
            self.ops,
            [x.ravel(order="F") for x in F.a],
            s.terminal(fun, left, right).coefficients,
            o.maturity,
        )

    def evaluate(self, Y, s, x, V, left, right):
        # Vectorized conditional values; evaluation states may also be jets.
        a = self.a.values(V[:, 0])
        b = self.b.values(V[:, 1])
        L = s.log.values(x)
        return (
            Y[:, :, :, None]
            * a[:, None, None, :]
            * b[None, :, None, :]
            * L[None, None, :, None]
        ).sum(axis=0).sum(axis=0).sum(axis=0) + s.anchor(x, left, right)


def batch_action(ops, X, t):
    """Matrix-free multi-RHS exponential of the four-block Taylor generator."""
    N = ops[0].size
    shape = ops[0].shape

    def tensor_action(op, x, adj=False):
        Z = x.reshape(shape + (x.shape[1],), order="F")
        out = np.zeros_like(Z)
        for q, abc in op.terms:
            V = Z
            for ax, A in enumerate(abc):
                V = np.moveaxis(np.tensordot(A.T if adj else A, V, axes=(1, ax)), 0, ax)
            out += q * V
        return out.reshape(N, -1, order="F")

    def action(x, adj=False):
        x = np.asarray(x)
        vector = x.ndim == 1
        A = x.reshape(4, N, -1)
        Y = np.zeros_like(A)
        for k, ps in enumerate(RING.pairs):
            for i, j in ps:
                if adj:
                    Y[j] += tensor_action(ops[i], A[k], True)
                else:
                    Y[k] += tensor_action(ops[i], A[j])
        out = Y.reshape(4 * N, -1)
        return out[:, 0] if vector else out

    G = LinearOperator(
        (4 * N, 4 * N),
        matvec=action,
        rmatvec=lambda x: action(x, True),
        matmat=action,
        rmatmat=lambda x: action(x, True),
        dtype=float,
    )
    init = np.vstack([X, np.zeros((3 * N, X.shape[1]))])
    Y = expm_multiply(t * G, init, traceA=4 * t * ops[0].trace).reshape(4, N, -1)
    return Jet.pack(Y)
