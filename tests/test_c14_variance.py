"""Independent high-precision checks of normalized factor jets and the power ladder."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.special import gamma, roots_genlaguerre

from benchmarks.spectral.variance_multiplication import _sqrt_gamma_ratio
from joint_heston.spectral import Basis
from joint_heston.spectral.variance_connection import connection_factor, raise_power


def decimal_diagonal(k, s, t, mode):
    """Integrate the squared Laguerre polynomial termwise against tilted gamma moments."""
    with localcontext() as ctx:
        ctx.prec = 110
        k, s, t = (Decimal(str(x)) for x in (k, s, t))
        h = Decimal("1e-16")
        half = Decimal("0.5")
        cache = {}

        def polynomial(shape):
            if shape not in cache:
                # L_n^{k-1}(x)/L_n^{k-1}(0) = hyp1f1(-n; k; x).
                coeff = [Decimal(1)]
                norm = Decimal(1)
                for j in range(mode):
                    coeff.append(-coeff[-1] * (mode - j) / ((shape + j) * (j + 1)))
                    norm *= (shape + j) / (j + 1)
                squared = [Decimal(0)] * (2 * mode + 1)
                for i, a in enumerate(coeff):
                    for j, b in enumerate(coeff):
                        squared[i + j] += a * b
                cache[shape] = squared, norm * _sqrt_gamma_ratio(shape)
            return cache[shape]

        def entry(shape, scale, tilt, power=0):
            poly, pref = polynomial(shape)
            a = 1 + scale * tilt
            mass = (scale / a) ** half / a**shape
            for j in range(power):
                mass *= (shape + half + j) * scale / a
            factor = Decimal(1)
            result = poly[0]
            for j, v in enumerate(poly[1:]):
                factor *= (shape + half + power + j) / a
                result += v * factor
            return pref * mass * result

        def partials(shape, scale):
            return entry(shape, scale, t)

        B = partials(k, s)
        kk = (partials(k + h, s) - 2 * B + partials(k - h, s)) / h**2
        ks = (
            partials(k + h, s + h)
            - partials(k + h, s - h)
            - partials(k - h, s + h)
            + partials(k - h, s - h)
        ) / (4 * h * h)
        ss = (partials(k, s + h) - 2 * B + partials(k, s - h)) / h**2
        return np.array(
            [
                B,
                (partials(k + h, s) - partials(k - h, s)) / (2 * h),
                (partials(k, s + h) - partials(k, s - h)) / (2 * h),
                kk,
                ks,
                ss,
                -entry(k, s, t, 1),
                -(entry(k + h, s, t, 1) - entry(k - h, s, t, 1)) / (2 * h),
                -(entry(k, s + h, t, 1) - entry(k, s - h, t, 1)) / (2 * h),
                entry(k, s, t, 2),
            ],
            float,
        )


@pytest.mark.parametrize(
    "k,s,t,mode",
    [
        (0.9, 0.02, 50, 15),
        (1.4, 0.02, 1e5, 24),
        (20.0, 0.001, 100, 15),
        (0.2, 0.02, 0, 31),
        (1.4, 0.02, 1e5, 255),
    ],
)
def test_normalized_factor_against_high_precision_moments(k, s, t, mode):
    from dataclasses import astuple

    expected = decimal_diagonal(k, s, t, mode)
    jet = Basis(k, s, mode + 1).multiplication_jet(0.5, t)
    actual = [v[mode, mode] for v in astuple(jet)]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    "tilts", ([1.0, 20.0, 70.0], [1.0 + 0.1j, 20.0 - 1j, 70.0 + 2j])
)
def test_batched_power_ladder(tilts):
    k, s, d = 1.4, 0.02, 0.5
    ts = np.array(tilts)
    n = 12
    basis = Basis(k, s, n)
    L = connection_factor(n, k, s, d, ts, 2)
    for _ in range(3):
        L = raise_power(L, k, s, d, ts, 2)
        d += 1
        np.testing.assert_allclose(
            L, connection_factor(n, k, s, d, ts, 2), atol=2e-12, rtol=3e-11
        )
        # After rescaling by 1+s*t the integrand is a polynomial of degree
        # at most 2n-2. The n-node gamma rule integrates it exactly.
        nodes, weights = roots_genlaguerre(n, k + d - 1)
        for t, factor in zip(ts, L[0]):
            a = 1 + s * t
            values = basis.values(s * nodes / a)
            projected = ((values * weights) @ values.T) * (
                s**d / (gamma(k) * a ** (k + d))
            )
            np.testing.assert_allclose(
                factor @ factor.T, projected, atol=2e-12, rtol=3e-11
            )


def test_column_recovers_after_diagonal_underflow():
    n, col = 255, 101
    factor = Basis(1.4, 0.02, n + 1).multiplication_factor(0.5, 1e5)
    with localcontext() as ctx:
        ctx.prec = 90
        k, s, d, a = map(Decimal, ("1.4", "0.02", "0.5", "2001"))
        theta = 1 - 1 / a
        m = n - col
        binom = [Decimal(1)]
        tilted = [Decimal(1)]
        for i in range(1, m + 1):
            binom.append(binom[-1] * (d - i + 1) / i)
            tilted.append(-tilted[-1] * (k + d + col + i - 1) * theta / i)
        f = sum(u * v for u, v in zip(binom, reversed(tilted)))
        ratio2 = Decimal(1)
        for i in range(n):
            ratio2 *= (i + 1) / (k + i)
            if i < col:
                ratio2 *= (k + d + i) / (i + 1)
        norm = (s**d * _sqrt_gamma_ratio(k) * ratio2 / a ** (k + d)).sqrt()
        expected = float(norm * a ** (-col) * f)
    assert factor[col, col] == 0 and expected != 0
    np.testing.assert_allclose(factor[n, col], expected, rtol=1e-12, atol=0.0)
