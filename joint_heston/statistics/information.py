"""Information/uncertainty diagnostics and covariance-aware observation selection."""

from dataclasses import dataclass

import numpy as np


def hac_covariance(scores, lags=0):
    """Bartlett long-run covariance of time-aligned estimating-equation rows."""
    S = np.asarray(scores, float)
    if S.ndim != 2 or len(S) < 2 or not np.isfinite(S).all() or not 0 <= lags < len(S):
        raise ValueError("Invalid score sample or lag")
    S = S - S.mean(0)
    n = len(S)
    C = S.T @ S / n
    for j in range(1, lags + 1):
        A = S[j:].T @ S[:-j] / n
        C += (1 - j / (lags + 1)) * (A + A.T)
    return (C + C.T) / 2


@dataclass(frozen=True)
class InformationResult:
    matrix: np.ndarray
    rank: int
    singular_values: np.ndarray
    covariance: np.ndarray | None
    profiled: np.ndarray | None
    notes: str


def information(J, cov, targets=None, weight=None, sample_size=1):
    J = np.asarray(J, float)
    C = np.asarray(cov, float)
    if (
        J.ndim != 2
        or C.shape != (J.shape[0],) * 2
        or not np.allclose(C, C.T)
        or sample_size <= 0
    ):
        raise ValueError("Invalid GMM inputs")
    np.linalg.cholesky(C)  # raises unless cov is positive definite
    W = (
        np.linalg.solve(C, np.eye(len(C)))
        if weight is None
        else np.asarray(weight, float)
    )
    if (
        W.shape != C.shape
        or not np.allclose(W, W.T)
        or np.min(np.linalg.eigvalsh(W)) <= 0
    ):
        raise ValueError("Positive definite weights required")
    A = J.T @ W @ J
    sv = np.linalg.svd(A, compute_uv=False)
    rank = int(np.linalg.matrix_rank(A))
    V = None
    if rank == J.shape[1]:
        B = np.linalg.inv(A)
        V = B @ J.T @ W @ C @ W @ J @ B / sample_size
    prof = None
    if targets is not None:
        ids = list(targets)
        n = [i for i in range(J.shape[1]) if i not in ids]
        prof = A[np.ix_(ids, ids)]
        if n:
            B = A[np.ix_(ids, n)]
            prof -= B @ np.linalg.pinv(A[np.ix_(n, n)], hermitian=True) @ B.T
        prof = (prof + prof.T) / 2
    return InformationResult(
        A,
        rank,
        sv,
        V,
        prof,
        "GMM sandwich covariance conditional on valid moment covariance and asymptotic assumptions; not an identification guarantee.",
    )


def select_observations(J, cov, budget, targets=None, ridge=1e-8, mandatory=()):
    """Greedy D-optimal or profiled D-optimal subset, using full quote covariance
    for every candidate subset. Ridge stabilizes logdet and is reported explicitly.
    """
    J = np.asarray(J, float)
    C = np.asarray(cov, float)
    chosen = list(mandatory)
    n = len(J)
    if (
        C.shape != (n, n)
        or not 1 <= budget <= n
        or len(set(chosen)) != len(chosen)
        or len(chosen) > budget
        or any(i < 0 or i >= n for i in chosen)
        or ridge <= 0
    ):
        raise ValueError("Invalid design controls")
    np.linalg.cholesky(C)
    trace = []

    def utility(idx):
        I = J[idx].T @ np.linalg.solve(C[np.ix_(idx, idx)], J[idx]) + ridge * np.eye(
            J.shape[1]
        )
        A = I
        if targets is not None:
            t = list(targets)
            r = [i for i in range(J.shape[1]) if i not in t]
            A = I[np.ix_(t, t)]
            if r:
                B = I[np.ix_(t, r)]
                A = A - B @ np.linalg.solve(I[np.ix_(r, r)], B.T)
        sign, val = np.linalg.slogdet(A)
        return float(val) if sign > 0 else -np.inf

    while len(chosen) < budget:
        i = max(
            (i for i in range(n) if i not in chosen),
            key=lambda i: utility(chosen + [i]),
        )
        chosen.append(i)
        trace.append(utility(chosen))
    return {
        "indices": tuple(chosen),
        "utilities": tuple(trace),
        "ridge": ridge,
        "information": information(J[chosen], C[np.ix_(chosen, chosen)], targets),
    }
