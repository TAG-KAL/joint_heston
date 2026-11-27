"""Admissible normalized Cholesky map."""

import numpy as np


def normalized_correlation(coords):
    """C.10.3a: six unconstrained lower-triangular coordinates -> SPD correlation."""
    coords = np.asarray(coords, float)
    if coords.shape != (6,) or not np.isfinite(coords).all():
        raise ValueError("Expected six finite coordinates")
    T = np.eye(4)
    T[np.tril_indices(4, -1)] = coords
    B = T @ T.T
    d = np.sqrt(np.diag(B))
    return B / d[:, None] / d[None, :]
