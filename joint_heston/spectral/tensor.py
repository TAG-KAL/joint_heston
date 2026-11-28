"""Matrix-free two-factor generator and autonomous response."""

import numpy as np
from scipy.linalg import expm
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

    def separable(self):
        """Factor generators (L, R, s) if the sum is L(x)I + I(x)R + sI, else None."""
        if not hasattr(self, "_separable"):
            self._separable = _split_separable(self)
        return self._separable

    def propagate(self, X, t):
        if t == 0:
            return X.copy()
        split = self.separable()
        if split is not None:
            return separable_propagate(*split, X, t)
        return expm_multiply(
            t * self.linear(), X.ravel(order="F"), traceA=t * self.trace
        ).reshape(self.shape, order="F")

    def reduce(self, U, V):
        shape = (U.shape[1], V.shape[1])
        if (
            self._density_matrix is None
            or self._density_weight == 0
            or len(self._density_terms)
        ):
            return Tensor(
                shape, [(q, U.T @ A @ U, V.T @ B @ V) for q, A, B in self.terms]
            )
        # A dense projection without separable terms: Galerkin-reduce the matrix
        # itself, vec(U^T X V) = (V (x) U)^T vec(X) in column-major order.
        if np.iscomplexobj(U) or np.iscomplexobj(V):
            raise ValueError("Dense density reduction requires real bases")
        K = np.kron(V, U)
        return Tensor(
            shape,
            [(q, U.T @ A @ U, V.T @ B @ V) for q, A, B in self._terms],
            self._density_weight,
            density_matrix=K.T @ self._density_matrix @ K,
        )


def _split_separable(op):
    """Return (L, R, s) when op is exactly L X + X R^T + s X, else None."""
    if op._density_matrix is not None and op._density_weight != 0:
        return None
    n1, n2 = op.shape
    I1, I2 = np.eye(n1), np.eye(n2)
    L = np.zeros((n1, n1), complex)
    R = np.zeros((n2, n2), complex)
    s = 0j
    for q, A, B in op._terms:
        left = A.shape == I1.shape and np.array_equal(A, I1)
        right = B.shape == I2.shape and np.array_equal(B, I2)
        if left and right:
            s += q
        elif right:
            L += q * A
        elif left:
            R += q * B
        else:
            return None
    return L, R, s


def separable_propagate(L, R, s, X, t):
    """exp(t(L(x)I + I(x)R + s)) acting on X: e^{ts} expm(tL) X expm(tR)^T."""
    if t == 0:
        return np.array(X, complex)
    return np.exp(t * s) * (expm(t * L) @ X @ expm(t * R).T)


def compress_terms(terms, shape, rtol=1e-14):
    """Van Loan (Kronecker-rank) compression of sum q A (x) B, A (n1,n1), B (n2,n2).

    The rearranged (n1^2, n2^2) matrix sum q vec(A) vec(B)^T is truncated so
    the discarded singular values have Frobenius norm <= rtol times the total.
    Returns the original terms when the rank is not reduced.
    """
    terms = [(q, A, B) for q, A, B in terms if q != 0]
    if len(terms) < 2:
        return list(terms)
    n1, n2 = shape
    left = np.stack([q * np.asarray(A).ravel() for q, A, _ in terms], axis=1)
    right = np.stack([np.asarray(B).ravel() for _, _, B in terms], axis=1)
    Q1, R1 = np.linalg.qr(left)
    Q2, R2 = np.linalg.qr(right)
    u, sigma, vh = np.linalg.svd(R1 @ R2.T)
    tail = np.sqrt(np.cumsum((sigma**2)[::-1])[::-1])
    total = tail[0] if len(tail) else 0.0
    keep = int(np.count_nonzero(tail > rtol * total))
    if keep >= len(terms) or total == 0:
        return list(terms)
    A = (Q1 @ u[:, :keep]).T.reshape(keep, n1, n1)
    B = (Q2 @ vh[:keep].T).T.reshape(keep, n2, n2)
    return [(sigma[k], A[k], B[k]) for k in range(keep)]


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
        # full = ref + cross term by term, so cross(a) + full(b) shares one
        # application of the (density-dominated) correlation operator.
        return np.r_[
            ref.action(a).ravel(order="F"),
            (ref.action(b) + cross.action(a + b)).ravel(order="F"),
        ]

    def rmv(x):
        a = x[:n].reshape(sh, order="F")
        b = x[n:].reshape(sh, order="F")
        shared = cross.adjoint(b)
        return np.r_[
            (ref.adjoint(a) + shared).ravel(order="F"),
            (ref.adjoint(b) + shared).ravel(order="F"),
        ]

    op = LinearOperator((2 * n, 2 * n), matvec=mv, rmatvec=rmv, dtype=np.complex128)
    y = expm_multiply(
        t * op,
        np.r_[X.ravel(order="F"), np.zeros(n, complex)],
        traceA=t * (full.trace + ref.trace),
    )
    return y[n:].reshape(sh, order="F")
