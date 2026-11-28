"""Exponential action on reachable coefficients of a truncated Taylor product."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

FIRST_ORDER_PAIRS = (((0, 0),), ((0, 1), (1, 0)))


def taylor_action(pairs, initial, t, nonzero, operator, base_trace):
    """Propagate (coefficient, state[, RHS]); omitted coefficients are exactly zero.

    pairs are ordered by total degree, so every off-diagonal dependency precedes
    its output. operator(i, dense) constructs each required block once.
    """
    count, n = initial.shape[:2]
    X = initial.reshape(count, n, -1)
    active = {}
    edges = []
    for k, products in enumerate(pairs):
        if np.any(X[k]) or any(nonzero[i] and j in active for i, j in products):
            active[k] = len(active)
            edges.extend(
                (active[k], i, active[j])
                for i, j in products
                if nonzero[i] and j in active
            )
    if not edges or t == 0:
        return initial.copy()

    size = n * len(active)
    dense = size <= 768
    used = {i for _, i, _ in edges}
    blocks = {i: operator(i, dense) for i in used}
    if dense:
        G = np.zeros((size, size), dtype=initial.dtype)
        for k, i, j in edges:
            G[k * n : (k + 1) * n, j * n : (j + 1) * n] += blocks[i]
    else:

        def action(x, adj=False):
            values = x.reshape(len(active), n, -1)
            out = np.zeros(values.shape, np.result_type(values, complex))
            for k, i, j in edges:
                if adj:
                    out[j] += blocks[i].rmatmat(values[k])
                else:
                    out[k] += blocks[i].matmat(values[j])
            return out.reshape(x.shape)

        G = LinearOperator(
            (size, size),
            matvec=action,
            matmat=action,
            rmatvec=lambda x: action(x, True),
            rmatmat=lambda x: action(x, True),
            dtype=initial.dtype,
        )
    indices = list(active)
    evolved = expm_multiply(
        t * G, X[indices].reshape(size, -1), traceA=t * len(active) * base_trace
    )
    result = np.zeros_like(initial)
    result[indices] = evolved.reshape((len(indices), *initial.shape[1:]))
    return result
