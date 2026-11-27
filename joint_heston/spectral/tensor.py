"""Matrix-free two-factor generator and autonomous response."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply


class Tensor:
    """Sum q A X B^T. All vectorization is column major."""

    def __init__(self, shape, terms):
        self.shape = tuple(shape)
        self.terms = [(q, A, B) for q, A, B in terms if q != 0]

    def action(self, X):
        return sum(
            (q * (A @ X @ B.T) for q, A, B in self.terms), np.zeros(self.shape, complex)
        )

    def adjoint(self, X):
        return sum(
            (np.conj(q) * (A.conj().T @ X @ B.conj()) for q, A, B in self.terms),
            np.zeros(self.shape, complex),
        )

    @property
    def trace(self):
        return sum(q * np.trace(A) * np.trace(B) for q, A, B in self.terms)

    def linear(self):
        n = np.prod(self.shape)
        return LinearOperator(
            (n, n),
            matvec=lambda x: self.action(x.reshape(self.shape, order="F")).ravel(
                order="F"
            ),
            rmatvec=lambda x: self.adjoint(x.reshape(self.shape, order="F")).ravel(
                order="F"
            ),
            dtype=np.complex128,
        )

    def dense(self):
        return sum(
            (q * np.kron(B, A) for q, A, B in self.terms),
            np.zeros((np.prod(self.shape),) * 2, complex),
        )

    def propagate(self, X, t):
        if t == 0:
            return X.copy()
        return expm_multiply(
            t * self.linear(), X.ravel(order="F"), traceA=t * self.trace
        ).reshape(self.shape, order="F")

    def reduce(self, U, V):
        return Tensor(
            (U.shape[1], V.shape[1]),
            [(q, U.T @ A @ U, V.T @ B @ V) for q, A, B in self.terms],
        )


def generators(P, c, bases, density=()):
    a, b = bases
    G = []
    for i, x in enumerate(bases):
        kp = P.factors[i].kappa_p
        G.append(
            np.diag(-np.arange(x.n) * kp) + (c.b[i] + kp) * x.T + c.c[i] * x.s * x.J
        )
    I, J = np.eye(a.n), np.eye(b.n)
    shape = (a.n, b.n)
    zero = [(1, G[0], J), (1, I, G[1]), (c.j, I, J)]
    E = [
        (c.cross, a.R, b.R),
        (c.ell12, a.R, b.P),
        (c.ell21, a.P, b.R),
        (c.d12, a.P, b.P),
    ] + [(c.density_weight * q, A, B) for q, A, B in density if c.density_weight != 0]
    return Tensor(shape, zero + E), Tensor(shape, zero), Tensor(shape, E), G


def finite_response(full, ref, cross, X, t):
    """Autonomous triangular response, exact at finite cutoff up to exponential action error."""
    n = int(np.prod(full.shape))
    sh = full.shape
    if not cross.terms or t == 0:
        return np.zeros(sh, complex)

    def mv(x):
        a = x[:n].reshape(sh, order="F")
        b = x[n:].reshape(sh, order="F")
        return np.r_[
            ref.action(a).ravel(order="F"),
            (cross.action(a) + full.action(b)).ravel(order="F"),
        ]

    def rmv(x):
        a = x[:n].reshape(sh, order="F")
        b = x[n:].reshape(sh, order="F")
        return np.r_[
            (ref.adjoint(a) + cross.adjoint(b)).ravel(order="F"),
            full.adjoint(b).ravel(order="F"),
        ]

    op = LinearOperator((2 * n, 2 * n), matvec=mv, rmatvec=rmv, dtype=np.complex128)
    y = expm_multiply(
        t * op,
        np.r_[X.ravel(order="F"), np.zeros(n, complex)],
        traceA=t * (full.trace + ref.trace),
    )
    return y[n:].reshape(sh, order="F")
