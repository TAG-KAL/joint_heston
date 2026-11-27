"""Real two-factor snapshot POD."""

import numpy as np


def reduced_bases(snapshots, r):
    """Real snapshot POD with constant mode explicitly retained."""

    def side(xs):
        n = xs[0].shape[0]
        e = np.eye(n)[:, :1]
        A = np.hstack([y for x in xs for y in (x.real, x.imag)])
        A -= e @ (e.T @ A)
        U, _, _ = np.linalg.svd(A[1:, :], full_matrices=True)
        return np.column_stack(
            [e, np.vstack([np.zeros((1, min(r, n) - 1)), U[:, : min(r, n) - 1]])]
        )

    if not snapshots or r < 1:
        raise ValueError("Need snapshots and positive rank")
    return side(snapshots), side([x.T for x in snapshots])
