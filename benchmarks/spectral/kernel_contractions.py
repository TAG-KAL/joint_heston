"""Time a finite return kernel using scalar and batched tensor contractions."""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from joint_heston import DirectReturnFilter, Engine, benchmark


def run():
    return_filter = DirectReturnFilter(
        Engine(benchmark(), 6), log_modes=20, log_scale=12.0, jump_nodes=24
    )
    generator = return_filter.G
    log_delta = return_filter.log.values(0.0)
    terminal = np.kron(log_delta[:, None], np.eye(return_filter.n))
    duration = 0.025

    # Providing only vector callbacks makes LinearOperator apply each column separately.
    scalar_operator = LinearOperator(
        (generator.size, generator.size),
        matvec=generator.action,
        rmatvec=lambda vector: generator.action(vector, True),
        dtype=float,
    )
    batched_operator = generator.linear()

    started = perf_counter()
    scalar_kernel = expm_multiply(
        duration * scalar_operator, terminal, traceA=duration * generator.trace
    )
    scalar_seconds = perf_counter() - started
    started = perf_counter()
    batched_kernel = expm_multiply(
        duration * batched_operator, terminal, traceA=duration * generator.trace
    )
    batched_seconds = perf_counter() - started

    print(
        "kernel shape",
        batched_kernel.shape,
        "scalar-RHS seconds",
        scalar_seconds,
        "batch seconds",
        batched_seconds,
        "max absolute difference",
        np.max(abs(scalar_kernel - batched_kernel)),
        "speed ratio",
        scalar_seconds / batched_seconds,
    )


if __name__ == "__main__":
    run()
