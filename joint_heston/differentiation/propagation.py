"""Default propagation of value and derivative coefficients on the variance engine.

The independent reference is a Kronecker sum, so its Taylor ring exponential
factors exactly into one-factor ring exponentials. The full finite generator
uses one dense augmented Taylor action at small sizes and a matrix-free Krylov
action otherwise, with each coupling operator assembled once when its
rational-potential quadrature terms make that cheaper.

The C.13.18 shared contour (numerics.variance_exponential.variance_derivatives)
was measured against these paths for Engine.sensitivity/second at cutoffs
16 and 24. It was slower in most cases, often failed its a-priori residual
acceptance for second-order hierarchies, and is therefore not the default.
"""

import numpy as np

# Up to this augmented dimension a dense Taylor action is fastest.
DENSE_LIMIT = 768
FIRST_ORDER_PAIRS = (((0, 0),), ((0, 1), (1, 0)))


def ring_propagate(pairs, ops, initial, time, independent):
    """exp(time A(e)) on normalized Taylor components (component, N1, N2).

    pairs[k] lists ring products (i, j): operator coefficient i acting on
    component j. ops are spectral Tensors; ops[0] is the base generator.
    """
    initial = np.asarray(initial, complex)
    if time == 0:
        return initial.copy()
    if independent:
        # Deferred: the numerics package imports the pricing layer.
        from ..numerics.variance_exponential import separable_taylor

        result = separable_taylor(pairs, ops, initial, time)
        if result is not None:
            return result
    if len(initial) * initial[0].size <= DENSE_LIMIT:
        return _dense_ring(pairs, ops, initial, time)
    return _krylov_ring(pairs, ops, initial, time)


def _dense_ring(pairs, ops, initial, time):
    """Dense action of the block lower-triangular Taylor system's exponential."""
    from scipy.sparse.linalg import expm_multiply

    count, shape = len(initial), initial.shape[1:]
    size = initial[0].size
    blocks = {}
    M = np.zeros((count * size, count * size), complex)
    for k, ps in enumerate(pairs):
        for i, j in ps:
            if ops[i] is None:
                continue
            if i not in blocks:
                blocks[i] = ops[i].dense()
            M[k * size : (k + 1) * size, j * size : (j + 1) * size] += blocks[i]
    x = np.concatenate([a.ravel(order="F") for a in initial])
    y = expm_multiply(time * M, x, traceA=time * np.trace(M)).reshape(count, size)
    return np.stack([a.reshape(shape, order="F") for a in y])


def _krylov_ring(pairs, ops, initial, time):
    """Matrix-free Krylov action of the Taylor system in complex arithmetic."""
    from scipy.sparse.linalg import LinearOperator, expm_multiply

    from ..numerics.variance_exponential import TensorCoupling

    count, shape = len(initial), initial.shape[1:]
    size = initial[0].size
    used = [
        (k, i, j) for k, ps in enumerate(pairs) for i, j in ps if ops[i] is not None
    ]
    couplings = {i: TensorCoupling(ops[i]) for _, i, _ in used}

    def apply(x, adjoint):
        blocks = np.asarray(x).reshape(count, size, -1)
        out = np.zeros(blocks.shape, complex)
        for k, i, j in used:
            if adjoint:
                out[j] += couplings[i].batch_action(blocks[k], True)
            else:
                out[k] += couplings[i].batch_action(blocks[j])
        return out.reshape(count * size, -1)

    operator = LinearOperator(
        (count * size,) * 2,
        matvec=lambda x: apply(x, False).ravel(),
        rmatvec=lambda x: apply(x, True).ravel(),
        matmat=lambda x: apply(x, False),
        rmatmat=lambda x: apply(x, True),
        dtype=complex,
    )
    x = np.concatenate([a.ravel(order="F") for a in initial])
    y = expm_multiply(time * operator, x, traceA=time * count * ops[0].trace)
    return np.stack([a.reshape(shape, order="F") for a in y.reshape(count, size)])
