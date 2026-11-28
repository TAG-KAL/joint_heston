"""C.13 variance multiplication benchmarks and independent coefficient checks.

Run with one BLAS thread. Each timed matrix build uses a new shape, and the
legacy value comparison includes construction of the corresponding quadrature.
"""

import argparse
from decimal import Decimal, localcontext
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import norm
from scipy.special import gammaln, roots_genlaguerre

from joint_heston.differentiation.second_order import BasisJet, Jet, laguerre
from joint_heston.spectral import Basis


def _sqrt_gamma_ratio(k):
    """Gamma(k+1/2)/Gamma(k) via shifted Stirling expansion in Decimal."""
    half = Decimal("0.5")

    # At x >= 1024 the first omitted log-Gamma term is below 1e-67.
    def stirling(x):
        result = (x - half) * x.ln() - x
        bernoulli = (
            (1, 6),
            (-1, 30),
            (1, 42),
            (-1, 30),
            (5, 66),
            (-691, 2730),
            (7, 6),
            (-3617, 510),
            (43867, 798),
            (-174611, 330),
            (854513, 138),
            (-236364091, 2730),
        )
        for i, (num, den) in enumerate(bernoulli, 1):
            j = 2 * i
            result += Decimal(num) / (den * j * (j - 1) * x ** (j - 1))
        return result

    ratio = (stirling(k + half + 1024) - stirling(k + 1024)).exp()
    for i in range(1024):
        ratio *= (k + i) / (k + half + i)
    return ratio


def decimal_diagonals(modes):
    """All six entries from C.13.4b, using high-precision finite differences."""
    with localcontext() as ctx:
        ctx.prec = 80
        k, s = Decimal("0.9"), Decimal("0.02")
        h = Decimal("1e-14")
        half = Decimal("0.5")
        n = max(modes) + 1
        binom = [Decimal(1)]
        for j in range(1, n):
            binom.append(binom[-1] * (half - j + 1) / j)
        unit = {}
        for shape in (k - h, k, k + h):
            ratio = _sqrt_gamma_ratio(shape)
            q2 = [Decimal(1)]
            poch = [Decimal(1)]
            for j in range(1, n):
                q2.append(q2[-1] * j / (shape + j - 1))
                poch.append(poch[-1] * (shape + half + j - 1) / j)
            unit[shape] = {
                j: ratio
                * q2[j]
                * sum(binom[j - l] ** 2 * poch[l] for l in range(j + 1))
                for j in modes
            }

        out = {}
        for j in modes:

            def f(shape, scale, mode=j):
                return scale.sqrt() * unit[shape][mode]

            value = f(k, s)
            out[j] = np.array(
                [
                    value,
                    (f(k + h, s) - f(k - h, s)) / (2 * h),
                    (f(k, s + h) - f(k, s - h)) / (2 * h),
                    (f(k + h, s) - 2 * value + f(k - h, s)) / h**2,
                    (
                        f(k + h, s + h)
                        - f(k - h, s + h)
                        - f(k + h, s - h)
                        + f(k - h, s - h)
                    )
                    / (4 * h * h),
                    (f(k, s + h) - 2 * value + f(k, s - h)) / h**2,
                ],
                dtype=float,
            )
        return out


def quadrature_value(basis, delta=0.5, t=0.0):
    x, w = roots_genlaguerre(basis.n, basis.k + delta - 1)
    a = 1 + basis.s * t
    L = basis.values(basis.s * x / a)
    return (L * w) @ L.T * np.exp(
        delta * np.log(basis.s) - gammaln(basis.k) - (basis.k + delta) * np.log(a)
    ), int(np.count_nonzero(w == 0))


def quadrature_derivatives(basis):
    results = []
    for y, x in [((1, 0), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (0, 1))]:
        k, s = Jet(basis.k, y[0], x[0]), Jet(basis.s, y[1], x[1])
        nodes, weights = laguerre(basis.n, k + 0.5)
        basis_values = BasisJet.values(SimpleNamespace(n=basis.n, k=k, s=s), s * nodes)
        pref = (0.5 * s.log() + (k + 0.5).lgamma() - k.lgamma()).exp()
        results.append(pref * ((basis_values * weights) @ basis_values.T))
    kk, ks, ss = results
    return kk.v, kk.a[1], ss.a[1], kk.a[3], ks.a[3], ss.a[3]


def timed(fun, bases):
    elapsed = []
    for b in bases:
        start = perf_counter()
        result = fun(b)
        elapsed.append(perf_counter() - start)
    return result, median(elapsed)


def compare(cutoffs, repeats):
    from .benchmark_c12 import report

    reference = decimal_diagonals([n - 1 for n in cutoffs])
    for n in cutoffs:
        bases = [Basis(0.9 + (i - repeats + 1) * 1e-8, 0.02, n) for i in range(repeats)]
        (old, zeros), old_seconds = timed(quadrature_value, bases)
        gram, gram_seconds = timed(lambda b: b.multiply(0.5, 0), bases)
        partials, derivative_seconds = timed(
            lambda b: b.multiplication_derivatives(), bases
        )
        exact = reference[n - 1]
        values = np.array([v[-1, -1] for v in partials])
        np.testing.assert_allclose(values, exact, rtol=4e-11, atol=2e-14)
        fields = {}
        if n <= 128:
            old_jet, seconds = timed(quadrature_derivatives, bases)
            fields = {
                "quadrature_jet_seconds": seconds,
                "maximum_relative_jet_difference": max(
                    norm((a - b).ravel()) / norm(b.ravel())
                    for a, b in zip(old_jet, partials)
                ),
            }
        report(
            n=n,
            zero_quadrature_weights=zeros,
            quadrature_seconds=old_seconds,
            gram_seconds=gram_seconds,
            gram_derivative_seconds=derivative_seconds,
            matrix_relative_difference=np.linalg.norm(old - gram)
            / np.linalg.norm(gram),
            last_diagonal_quadrature=old[-1, -1],
            last_diagonal_gram=gram[-1, -1],
            decimal_absolute_errors=abs(values - exact).tolist(),
            **fields,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutoffs", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.cutoffs) < 1 or args.repeats < 1:
        parser.error("Positive cutoffs and repeat count required")
    compare(args.cutoffs, args.repeats)
