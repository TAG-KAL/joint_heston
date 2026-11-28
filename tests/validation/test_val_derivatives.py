"""Taylor-remainder tests: a correct derivative g makes f(x+hd) - f(x) - h g = O(h^2).

This catches wrong derivatives of any size, unlike a fixed-tolerance
comparison with finite differences. It does not need a step-size tuned to
the problem: halving h must divide the remainder by about four.
"""

import numpy as np
import pytest

from joint_heston import Arguments, Engine
from joint_heston.differentiation.structural import NAMES, from_natural, natural_vector
from validation.scenarios import get

DIRECTIONS = [
    "kappa_p1",
    "k1",
    "s1",
    "rho1",
    "kappa_q1",
    "kappa_p2",
    "k2",
    "s2",
    "rho2",
    "kappa_q2",
    *NAMES[10:],
]  # natural_vector order: per factor (kappa_p, k, s, rho, kappa_q), then scalars


def _remainders(name, index, method, n=6, tau=0.15, z=5j, omega=1):
    s = get(name)
    P = s.params
    x = natural_vector(P)
    d = np.zeros(19)
    d[index] = 1.0
    args = Arguments(z=z, omega=omega)
    sens = Engine(P, n).sensitivity(args, tau, s.variance, direction=d, method=method)
    f0, g = sens.value, sens.derivative
    scale = max(abs(x[index]), 0.05)
    out = []
    for h in (2e-2 * scale, 1e-2 * scale, 5e-3 * scale):
        f = (
            Engine(from_natural(P, x + h * d), n)
            .evaluate(args, tau, s.variance, method)
            .value
        )
        out.append((h, abs(f - f0 - h * g), abs(f - f0)))
    return g, out


@pytest.mark.parametrize("index", range(19), ids=DIRECTIONS)
@pytest.mark.parametrize("method", ["full", "triangular"])
def test_structural_sensitivity_is_second_order_accurate(index, method):
    if DIRECTIONS[index] == "lambda_p":
        pytest.skip("Q transform does not depend on lambda_p")
    g, rem = _remainders("benchmark", index, method)
    (h0, r0, f0), (_h1, r1, _), (_h2, r2, _) = rem
    if f0 < 1e-12:  # transform insensitive to this coordinate
        assert abs(g) < 1e-8
        return
    if r1 < 1e-11 * max(1.0, f0 / h0):  # remainder at roundoff: g is exact to precision
        return
    ratios = r0 / r1, r1 / r2
    assert all(2.5 < q < 6.0 for q in ratios), (
        f"{DIRECTIONS[index]}: remainder ratios {ratios} (want ~4); g={g}"
    )
