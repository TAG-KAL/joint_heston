"""Matrix-free two-factor generator and autonomous response."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .canonical_bands import CanonicalBands


class Tensor:
    """Sum q A X B^T. All vectorization is column major."""

    def __init__(
        self, shape, terms, density_weight=0, density_terms=(), density_matrix=None
    ):
        self.shape = tuple(shape)
        self._terms = [
            (q, A, B) for q, A, B in terms if q != 0 and np.any(A) and np.any(B)
        ]
        if density_matrix is None and density_weight != 0:
            self._terms.extend(
                (density_weight * q, A, B) for q, A, B in density_terms if q != 0
            )
        self._density_matrix = density_matrix
        self._density_weight = density_weight
        self._density_terms = density_terms

    @property
    def terms(self):
        if self._density_matrix is None:
            return self._terms
        return self._terms + [
            (self._density_weight * q, a, b) for q, a, b in self._density_terms
        ]

    def _density_action(self, X, adjoint=False):
        out = np.zeros(self.shape, complex)
        if self._density_matrix is not None:
            D = self._density_matrix
            weight = self._density_weight
            if adjoint:
                D = D.T
                weight = np.conj(weight)
            v = X.ravel(order="F")
            # The projection is real, including for complex transform arguments.
            y = D @ v.real
            if np.iscomplexobj(v):
                y = y + 1j * (D @ v.imag)
            out += weight * y.reshape(self.shape, order="F")
        return out

    def action(self, X):
        return sum(
            (q * (A @ X @ B.T) for q, A, B in self._terms), self._density_action(X)
        )

    def adjoint(self, X):
        return sum(
            (np.conj(q) * (A.conj().T @ X @ B.conj()) for q, A, B in self._terms),
            self._density_action(X, True),
        )

    @property
    def trace(self):
        base = sum(q * np.trace(A) * np.trace(B) for q, A, B in self._terms)
        if self._density_matrix is not None:
            base += self._density_weight * np.trace(self._density_matrix)
        return base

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
        result = sum(
            (q * np.kron(B, A) for q, A, B in self._terms),
            np.zeros((np.prod(self.shape),) * 2, complex),
        )

        if self._density_matrix is not None:
            result += self._density_weight * self._density_matrix
        return result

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


def correlation_terms(c, bases):
    a, b = bases
    return [
        (c.cross, a.R, b.R),
        (c.ell12, a.R, b.P),
        (c.ell21, a.P, b.R),
        (c.d12, a.P, b.P),
    ]


def generators(P, c, bases, density=(), density_matrix=None):
    a, b = bases
    G = [
        CanonicalBands.from_factor(f, c.b[i], c.c[i], bases[i].n).dense()
        for i, f in enumerate(P.factors)
    ]
    I, J = np.eye(a.n), np.eye(b.n)
    shape = (a.n, b.n)
    zero = [(1, G[0], J), (1, I, G[1]), (c.j, I, J)]
    E = correlation_terms(c, bases)
    projected = (c.density_weight, density, density_matrix)
    return (
        Tensor(shape, zero + E, *projected),
        Tensor(shape, zero),
        Tensor(shape, E, *projected),
        G,
    )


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
