"""Local finite-difference contract Greeks using cached propagated payoff tensors.
These differentiate the selected numerical approximation, not a certified continuum value.
"""

import numpy as np

from ..model import state


def local_greeks(pricer, contract, S, v, spot_step=1e-3, variance_step=1e-4):
    v = state(v)
    h = S * spot_step
    if S <= 0 or not 0 < spot_step < 1 or variance_step <= 0:
        raise ValueError("Invalid Greek step")
    f = lambda x, y: pricer.price(contract, x, y)
    p = f(S, v)
    up, dn = f(S + h, v), f(S - h, v)
    vega = []
    for i in range(2):
        d = np.zeros(2)
        d[i] = variance_step
        vega.append(
            (f(S, v + d) - f(S, v - d)) / (2 * variance_step)
            if v[i] >= variance_step
            else (f(S, v + d) - p) / variance_step
        )
    return {
        "value": p,
        "delta": (up - dn) / (2 * h),
        "gamma": (up - 2 * p + dn) / h**2,
        "variance_gradient": np.array(vega),
    }
