"""Compare batched tensor action with scalar-RHS contractions in same code.
Timings are local and matched to the same finite generator, not continuum errors.
"""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from joint_heston import DirectReturnFilter, Engine, benchmark


def run():
    F = DirectReturnFilter(
        Engine(benchmark(), 6), log_modes=20, log_scale=12.0, jump_nodes=24
    )
    G = F.G
    n = F.n
    X = np.kron(F.log.values(0.0)[:, None], np.eye(n))
    t = 0.025
    old = LinearOperator(
        (G.size, G.size),
        matvec=G.action,
        rmatvec=lambda x: G.action(x, True),
        dtype=float,
    )
    new = G.linear()
    a = perf_counter()
    Y = expm_multiply(t * old, X, traceA=t * G.trace)
    b = perf_counter() - a
    a = perf_counter()
    Z = expm_multiply(t * new, X, traceA=t * G.trace)
    c = perf_counter() - a
    print(
        "kernel shape",
        Z.shape,
        "scalar-RHS seconds",
        b,
        "batch seconds",
        c,
        "max absolute difference",
        np.max(abs(Y - Z)),
        "speed ratio",
        b / c,
    )


if __name__ == "__main__":
    run()
