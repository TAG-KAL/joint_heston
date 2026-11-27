"""Offline Tucker training, adaptive ranks and finite-operator error bound.
The bound is relative to the specified finite generator only. No claim of
floating-point rigorous interval arithmetic or continuum discretization error.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh, expm
from scipy.sparse.linalg import expm_multiply

from .reduction import TuckerBasis, reduced_action


@dataclass(frozen=True)
class CompressionResult:
    coefficients: np.ndarray
    rank: tuple | None
    bound: float
    status: str
    attempted: tuple


def _dense(G):
    n = G.size
    return sum(
        (q * np.kron(c, np.kron(b, a)) for q, (a, b, c) in G.terms), np.zeros((n, n))
    )


def _log_norm_upper(G, dense_limit):
    if G.size <= dense_limit:
        A = _dense(G)
        return float(
            eigvalsh((A + A.T) / 2, subset_by_index=[G.size - 1, G.size - 1])[0]
        )
    # General finite bound from spectral norm triangle inequality. Conservative.
    return float(
        sum(abs(q) * np.prod([np.linalg.norm(a, 2) for a in abc]) for q, abc in G.terms)
    )


def _int_exp(a, b, t):
    # integral exp(a*(t-s)+b*s) ds, avoiding subtractive cancellation
    if t == 0:
        return 0.0
    top = max(a, b) * t
    d = abs(a - b) * t
    if top > 700:
        return np.inf
    return t * np.exp(top) * (-np.expm1(-d) / d if d > 1e-10 else 1 - d / 2)


class CertifiedTucker:
    def __init__(
        self,
        G,
        snapshots,
        ranks,
        dense_limit=1200,
        max_reduced=2048,
        max_projection_entries=5_000_000,
    ):
        self.G = G
        self.ranks = tuple(tuple(r) for r in ranks)
        if not self.ranks or any(
            len(r) != 3
            or np.prod(r) > max_reduced
            or G.size * np.prod(r) > max_projection_entries
            for r in self.ranks
        ):
            raise ValueError("Invalid reduced rank budget")
        self.mu = _log_norm_upper(G, dense_limit)
        self.models = []
        for rank in self.ranks:
            B = TuckerBasis(snapshots, rank)
            R = reduced_action(G, B)
            A = _dense(R)
            U = np.kron(B.U[2], np.kron(B.U[1], B.U[0]))
            leak = (
                np.column_stack([G.action(U[:, i]) for i in range(U.shape[1])]) - U @ A
            )
            # Frobenius norm upper bounds spectral norm without expensive SVD.
            self.models.append((B, A, float(np.linalg.norm(leak, "fro"))))

    def propagate(self, X, t, source=None, tolerance=1e-5):
        if t < 0 or tolerance <= 0:
            raise ValueError("Invalid propagation controls")
        G = self.G
        x = np.asarray(X, float)
        f = np.zeros(G.shape) if source is None else np.asarray(source, float)
        attempted = []
        for rank, (B, A, leak) in zip(self.ranks, self.models):
            z = B.project(x).ravel(order="F")
            u = B.project(f).ravel(order="F")
            n = len(z)
            Aug = np.zeros((n + 1, n + 1))
            Aug[:n, :n] = A
            Aug[:n, -1] = u
            y0 = np.r_[z, 1.0]
            y = expm(t * Aug) @ y0
            Z = B.lift(y[:-1].reshape(rank, order="F"))
            init = float(np.linalg.norm(x - B.lift(B.project(x))))
            lf = float(np.linalg.norm(f - B.lift(B.project(f))))
            muR = float(eigvalsh((Aug + Aug.T) / 2, subset_by_index=[n, n])[0])
            e0 = (
                0.0
                if init == 0
                else np.exp(min(700, self.mu * t)) * init
                if self.mu * t <= 700
                else np.inf
            )
            # r(t)=[leak, (I-P)f] [z(t);1], bounded in norm by hypot.
            defect = np.hypot(leak, lf)
            bound = e0 + (
                0.0
                if defect == 0
                else defect * np.linalg.norm(y0) * _int_exp(self.mu, muR, t)
            )
            attempted.append((rank, float(bound)))
            if bound <= tolerance:
                return CompressionResult(
                    Z, rank, float(bound), "FINITE_BOUND_MET", tuple(attempted)
                )
        # Fall back to full action, no reduction error. Exponential action error separate.
        from scipy.sparse.linalg import LinearOperator

        n = G.size
        fv = f.ravel(order="F")

        def mv(x):
            x = np.asarray(x).ravel()
            return np.r_[G.action(x[:-1]) + fv * x[-1], 0.0]

        def rmv(x):
            x = np.asarray(x).ravel()
            return np.r_[G.action(x[:-1], True), fv @ x[:-1]]

        op = LinearOperator((n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float)
        y = expm_multiply(t * op, np.r_[x.ravel(order="F"), 1.0], traceA=t * G.trace)[
            :-1
        ]
        return CompressionResult(
            y.reshape(G.shape, order="F"), None, 0.0, "FULL_FALLBACK", tuple(attempted)
        )
