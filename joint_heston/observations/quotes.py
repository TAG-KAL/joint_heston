"""Gaussian measurement model for concurrent option, variance and funding quotes."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..contracts import LinearPerpetual, VarianceSwap


def gaussian_quote_likelihood(pricer, quotes, cov=None):
    """Create a particle-filter callback from Quote records; v is taken from particles.
    Cross-quote covariance optional. Expensive for many particles/variance swaps.
    """
    qs = tuple(quotes)
    n = len(qs)
    if n == 0:
        raise ValueError("No quotes")
    C = (
        np.diag([q.error_scale**2 for q in qs])
        if cov is None
        else np.asarray(cov, float)
    )
    if C.shape != (n, n) or not np.allclose(C, C.T):
        raise ValueError("Invalid measurement covariance")
    fac = cho_factor(C)
    logdet = 2 * np.log(np.diag(fac[0])).sum()
    P = pricer.engine.params

    def callback(V):
        V = np.asarray(V, float)
        Y = []
        for q in qs:
            if isinstance(q.contract, LinearPerpetual):
                vals = [
                    q.contract.funding_rate(P, v)
                    if q.quantity == "funding"
                    else q.contract.mark(q.S, v)
                    for v in V
                ]
            elif isinstance(q.contract, VarianceSwap):
                vals = [
                    q.contract.fair_strike(pricer.engine, v)
                    if q.quantity == "variance"
                    else q.contract.value(pricer.engine, v)
                    for v in V
                ]
            elif q.quantity == "variance":
                from ..instruments import variance_swap

                vals = [variance_swap(pricer.engine, float(q.contract), v) for v in V]
            else:
                vals = [pricer.price(q.contract, q.S, v) for v in V]
            Y.append(np.asarray(vals) - q.value)
        R = np.array(Y)
        return -0.5 * (
            np.einsum("ij,ij->j", R, cho_solve(fac, R)) + logdet + n * np.log(2 * np.pi)
        )

    return callback
