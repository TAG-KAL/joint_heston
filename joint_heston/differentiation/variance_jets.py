"""Composed structural jets for the existing Q terminal-exponential and
integrated variance routines, evaluated on a batch of moving states.
These are the same finite full/triangular approximations, not a new solver.
"""

import numpy as np

from ..statistics.jets import _jet_action
from .second_order import (
    RING,
    BasisJet,
    Jet,
    _tensor,
    diag,
    exp_action,
    mat,
    outer,
)


class QMomentJet:
    def __init__(self, E, p, bases=None):
        self.E = E
        self.p = p
        _kp, k, s, _rho, _kq, _a, _b, _c12, _c21, _lp, _lq, _sj, _mu, _m, _sig, *_ = p
        self.a, self.b = bases or [
            BasisJet(k[i], s[i], E.variance_shape[i]) for i in range(2)
        ]
        self.cache = {}

    def operators(self, z):
        kp, _k, s, rho, kq, aa, bb, c12, c21, _lp, lq, sj, mu, _m, sig, *_ = self.p
        a, b = self.a, self.b
        I, J = np.eye(a.n), np.eye(b.n)
        eta = rho * sig
        drift = self.E.params.r - self.E.params.q - lq * ((mu + sj * sj / 2).exp() - 1)
        j = drift * z + lq * ((mu * z + sj * sj * z * z / 2).exp() - 1)
        beta = eta * z - kq
        c = 0.5 * z * (z - 1)
        G = [
            -diag(np.arange(B.n)) * kp[i] + (beta[i] + kp[i]) * B.T + c * s[i] * B.J
            for i, B in enumerate((a, b))
        ]
        base = [(1, G[0], J), (1, I, G[1]), (j, I, J)]
        ext = [
            (aa * z * (z - 1), a.R, b.R),
            (c12 * sig[1] * z, a.R, b.P),
            (c21 * sig[0] * z, a.P, b.R),
            (bb * sig[0] * sig[1], a.P, b.P),
        ]
        return _tensor((a.n, b.n), base + ext), _tensor((a.n, b.n), base), beta, c, j

    def action(self, ops, init, T):
        shape = ops[0].shape
        y = _jet_action(ops, RING, np.array([x.ravel(order="F") for x in init.a]), T)
        return Jet.pack([x.reshape(shape, order="F").real for x in y])

    def eval(self, Y, V):
        return (
            (
                Y[:, :, None]
                * self.a.values(V[:, 0])[:, None, :]
                * self.b.values(V[:, 1])[None, :, :]
            )
            .sum(axis=0)
            .sum(axis=0)
        )

    def terminal(self, z, loads, T, V):
        from ..model import Arguments

        self.E._check(Arguments(z=z, p=tuple(loads), omega=1), T, V.v[0])
        key = (z, tuple(loads), T)
        if key not in self.cache:
            kp, k, s, *_ = self.p
            full, ref, beta, c, j = self.operators(z)
            a, b = self.a, self.b
            init = outer(a.project(loads[0]), b.project(loads[1]))
            Y = self.action(full, init, T) - self.action(ref, init, T)
            C = T * j
            ds = []
            for i in range(2):
                A = mat([[beta[i], c], [-kp[i] * s[i], 0]])
                xy = exp_action(A, Jet(np.array([loads[i], 1.0])), T)
                xy = Jet.pack([x.real for x in xy.a])
                ds.append(xy[0] / xy[1])
                C -= k[i] * xy[1].log()
            self.cache[key] = (Y, C, ds)
        Y, C, ds = self.cache[key]
        return self.eval(Y, V) + (C + V[:, 0] * ds[0] + V[:, 1] * ds[1]).exp()

    def cross_integrated(self, T, V):
        key = ("cross", T)
        if key not in self.cache:
            # Full variance generator forced by projection of sqrt(v1*v2),
            # identical to the endpoint gamma_cross tangent on the constant mode.
            full, *_ = self.operators(0.0)
            a, b = self.a, self.b
            shape = full[0].shape
            N = int(np.prod(shape))
            from scipy.sparse.linalg import LinearOperator, expm_multiply

            src = outer(a.R[:, 0], b.R[:, 0])
            f = np.array([x.ravel(order="F") for x in src.a])

            def action(x, adj=False):
                A = np.asarray(x).reshape(4, N + 1)
                Y = np.zeros_like(A, dtype=complex)
                for k, ps in enumerate(RING.pairs):
                    for i, j in ps:
                        if adj:
                            Y[j, :N] += (
                                full[i]
                                .adjoint(A[k, :N].reshape(shape, order="F"))
                                .ravel(order="F")
                            )
                            Y[j, N] += f[i] @ A[k, :N]
                        else:
                            Y[k, :N] += (
                                full[i]
                                .action(A[j, :N].reshape(shape, order="F"))
                                .ravel(order="F")
                                + f[i] * A[j, N]
                            )
                return Y.ravel()

            op = LinearOperator(
                (4 * (N + 1),) * 2,
                matvec=action,
                rmatvec=lambda x: action(x, True),
                dtype=complex,
            )
            X = np.zeros((4, N + 1), complex)
            X[0, N] = 1.0
            Y = expm_multiply(T * op, X.ravel(), traceA=4 * T * full[0].trace).reshape(
                4, N + 1
            )
            self.cache[key] = Jet.pack(
                [x[:N].real.reshape(shape, order="F") for x in Y]
            )
        return self.eval(self.cache[key], V)

    def variance_strike(self, T, V):
        kp, k, s, _rho, kq, aa, _bb, _c12, _c21, _lp, lq, sj, mu, *_ = self.p
        th = kp * k * s / kq
        I = th * T + (V - th) * (1 - (-kq * T).exp()) / kq
        cross = self.cross_integrated(T, V)
        return (I.sum(axis=1) + 2 * aa * cross) / T + lq * (sj * sj + mu * mu)
