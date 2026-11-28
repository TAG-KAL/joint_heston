"""Fixed Tucker projection for three-coordinate generators; offline training."""

import numpy as np

from ..direct import Tensor3


class TuckerBasis:
    def __init__(self, snapshots, ranks):
        snaps = [np.asarray(s, float) for s in snapshots]
        if (
            not snaps
            or any(s.shape != snaps[0].shape or s.ndim != 3 for s in snaps)
            or len(ranks) != 3
        ):
            raise ValueError("Invalid snapshots")
        self.U = []
        for ax, r in enumerate(ranks):
            if not 1 <= r <= snaps[0].shape[ax]:
                raise ValueError("Invalid rank")
            A = np.concatenate(
                [np.moveaxis(s, ax, 0).reshape(s.shape[ax], -1) for s in snaps], axis=1
            )
            self.U.append(np.linalg.eigh(A @ A.T)[1][:, -r:][:, ::-1])

    @staticmethod
    def apply(X, matrices):
        for ax, M in enumerate(matrices):
            X = np.moveaxis(np.tensordot(M, X, axes=(1, ax)), 0, ax)
        return X

    def project(self, X):
        return self.apply(X, [u.T for u in self.U])

    def lift(self, Z):
        return self.apply(Z, self.U)


def reduced_action(G, basis):
    return Tensor3(
        tuple(u.shape[1] for u in basis.U),
        [(q, tuple(u.T @ a @ u for u, a in zip(basis.U, abc))) for q, abc in G.terms],
    )


def residual_norm(G, basis, Z, source=None):
    X = basis.lift(Z)
    F = G.action(X.ravel(order="F")).reshape(G.shape, order="F")
    F = F if source is None else F + source
    return float(np.linalg.norm(F - basis.lift(basis.project(F))))


from dataclasses import dataclass

from scipy.linalg import expm


@dataclass(frozen=True)
class ReducedEvolution:
    coefficients: np.ndarray
    max_sampled_residual: float
    status: str


def propagate_reduced(G, basis, initial, t, source=None, residual_nodes=9):
    """Autonomous Tucker evolution with constant forcing. Sampled residual is not a bound."""
    if t < 0 or residual_nodes < 2:
        raise ValueError("Invalid reduced propagation controls")
    R = reduced_action(G, basis)
    z = basis.project(initial)
    f = np.zeros(R.shape) if source is None else basis.project(source)
    n = R.size
    A = np.zeros((n + 1, n + 1))
    for q, (a, b, c) in R.terms:
        A[:n, :n] += q * np.kron(c, np.kron(b, a))
    A[:n, n] = f.ravel(order="F")
    y0 = np.r_[z.ravel(order="F"), 1.0]
    res = []
    # Uniform sample times: one step exponential reused, not expm(s A) per node.
    times = np.linspace(0, t, residual_nodes)
    step = expm((times[1] - times[0]) * A)
    x = y0
    for k in range(residual_nodes):
        if k:
            x = step @ x
        y = x[:-1].reshape(R.shape, order="F")
        res.append(residual_norm(G, basis, y, source))
    return ReducedEvolution(basis.lift(y), max(res), "RESIDUAL_SAMPLED_NOT_CERTIFIED")
