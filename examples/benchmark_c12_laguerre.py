"""Reproduce C.12.6–9 finite Laguerre experiments with one BLAS thread.

The value-only real rule uses [0,2] for this specific Gaussian. The fixed FFT
uses a radius of 0.95 and 1024 nodes. These two fixed rules and the unstable
forward recurrence are local comparison methods. The production comparison
times value-only pricing and all five score columns at previously unseen jump parameters.
"""

import argparse
from functools import lru_cache
from statistics import median
from time import perf_counter

import numpy as np
from scipy.fft import fft
from scipy.integrate import quad_vec
from scipy.special import erfcx, eval_laguerre, roots_laguerre, roots_legendre

from joint_heston.direct import LogLaguerre
from joint_heston.spectral.log_algebra import (
    LaguerreTranslation,
    gaussian_hermite_rule,
    gaussian_sequences,
    laguerre_functions,
)

from .benchmark_c12 import report

H, MU, SIGMA = 8.0, -0.05, 0.12
MEANS = np.array([MU, -MU])


def timed(fn, repeats, *args):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn(*args)
        samples.append(perf_counter() - start)
    return result, median(samples)


def density(y):
    return np.exp(-0.5 * ((y - MEANS) / SIGMA) ** 2) / (np.sqrt(2 * np.pi) * SIGMA)


def independent(m):
    degrees = np.arange(2 * m)

    def integrand(y):
        values = eval_laguerre(degrees, H * y) * np.exp(-H * y / 2)
        return values[:, None] * density(y)

    return quad_vec(integrand, 0, 2.0, epsabs=1e-13, epsrel=1e-13, norm="max")[0]


@lru_cache(maxsize=16)
def real_grid(m, order):
    t, w = roots_legendre(order)
    y = 1 + t
    return y, laguerre_functions(2 * m, H * y) * w


def real_coefficients(m, grid, order):
    y, basis = grid(m, order)
    return basis @ density(y[:, None])


def refine_real(m, grid):
    previous = None
    for order in (32, 64, 128, 256, 512, 1024):
        values = real_coefficients(m, grid, order)
        if previous is not None and np.max(np.abs(values - previous)) < 5e-13:
            return values, order
        previous = values
    raise ArithmeticError("Real benchmark rule did not converge")


@lru_cache(maxsize=8)
def contour(m):
    size, radius = 1024, 0.95
    t = radius * np.exp(2j * np.pi * np.arange(size) / size)
    inv = 1 / (1 - t)
    return (
        (0.5 * H * (1 + t) * inv)[:, None],
        inv[:, None],
        radius ** (-np.arange(2 * m)) / size,
    )


def fft_coefficients(m, grid):
    s, inv, radial = grid(m)
    u = (SIGMA * s - MEANS / SIGMA) / np.sqrt(2)
    values = 0.5 * np.exp(-0.5 * (MEANS / SIGMA) ** 2) * erfcx(u) * inv
    return (fft(values, axis=0)[: 2 * m] * radial[:, None]).real


def forward_recurrence(m):
    # Store the two negative-index zeros explicitly.
    c = np.zeros((2 * m + 2, 2))
    s = H / 2
    c[2] = (
        0.5
        * np.exp(-0.5 * (MEANS / SIGMA) ** 2)
        * erfcx((SIGMA * s - MEANS / SIGMA) / np.sqrt(2))
    )
    p = H * (SIGMA**2 * s - MEANS)
    q = H * (SIGMA**2 * s + MEANS)
    b = H * SIGMA * np.exp(-0.5 * (MEANS / SIGMA) ** 2) / np.sqrt(2 * np.pi)
    for n in range(2 * m - 1):
        c[n + 3] = (
            (3 * n + 1 + p) * c[n + 2]
            + (1 - 3 * n + q) * c[n + 1]
            + (n - 1) * c[n]
            - (b if n == 0 else 0)
        ) / (n + 1)
    return c[2:]


def legacy_hermite(log):
    """Project each Hermite mark by independent split polynomial quadrature."""
    m = log.n
    y, w = gaussian_hermite_rule(64)
    nodes, weights = roots_laguerre(m)
    t, wt = roots_legendre(m)
    j = np.arange(m)[:, None]
    left = eval_laguerre(j, nodes) * weights
    result = np.zeros((2 * m, 2 * m))
    for mark, weight in zip(MU + SIGMA * y, w):
        a = H * abs(mark)
        same = left @ eval_laguerre(j, nodes + a).T
        u = (t + 1) * a / 2
        cross = (eval_laguerre(j, u) * (wt * a / 2)) @ eval_laguerre(j, a - u).T
        raw = np.block([[same, np.zeros_like(same)], [cross, same.T]])
        result += weight * np.exp(-a / 2) * (raw if mark >= 0 else raw.T)
    return log.T.T @ result @ log.T


def assemble(log, build, projection):
    raw = LaguerreTranslation(log, *build().T).raw_matrix()
    if projection == "householder":
        return log.project_matrix(raw)
    return log.T.T @ raw @ log.T


def compare_coefficients(m, repeats):
    log = LogLaguerre(m, H)
    ref, ref_time = timed(lambda: independent(m), repeats)
    _, order = refine_real(m, real_grid)
    # Each builder recomputes coefficients even when the grid is cached.
    methods = {
        "independent": lambda: independent(m),
        "fft_uncached": lambda: fft_coefficients(m, contour.__wrapped__),
        "fft_cached": lambda: fft_coefficients(m, contour),
        "real_uncached": lambda: refine_real(m, real_grid.__wrapped__)[0],
        "real_cached": lambda: refine_real(m, real_grid)[0],
        "real_cached_fixed": lambda: real_coefficients(m, real_grid, order),
        "forward_recurrence": lambda: forward_recurrence(m),
    }
    fft_coefficients(m, contour)
    ref_translation = LaguerreTranslation(log, *ref.T)
    reference_matrix = log.T.T @ ref_translation.raw_matrix() @ log.T
    for name, build in methods.items():
        values, seconds = (
            (ref, ref_time) if name == "independent" else timed(build, repeats)
        )
        error = float(np.max(np.abs(values - ref)))
        report(
            m=m,
            experiment="coefficients",
            method=name,
            seconds=seconds,
            max_abs_error=error,
            real_fixed_order=order,
        )
        if name != "forward_recurrence":
            np.testing.assert_allclose(values, ref, atol=2e-11, rtol=0)
        if name in ("independent", "fft_cached", "real_cached"):
            for projection in ("householder", "dense"):
                matrix, seconds = timed(assemble, repeats, log, build, projection)
                np.testing.assert_allclose(matrix, reference_matrix, atol=5e-11, rtol=0)
                report(
                    m=m,
                    experiment="complete_matrix",
                    method=name,
                    projection=projection,
                    seconds=seconds,
                    max_abs_error=float(np.max(np.abs(matrix - reference_matrix))),
                )

    legacy, old_seconds = timed(lambda: legacy_hermite(log), repeats)
    algebra, seconds = timed(
        lambda: log.gaussian_operator(MU, SIGMA, 64).matrix, repeats
    )
    np.testing.assert_allclose(algebra, legacy, atol=2e-12, rtol=2e-12)
    report(
        m=m,
        experiment="hermite_64_marks",
        legacy_seconds=old_seconds,
        algebra_seconds=seconds,
        speedup=old_seconds / seconds,
        matched_max_error=float(np.max(np.abs(algebra - legacy))),
        integrated_max_difference=float(np.max(np.abs(algebra - reference_matrix))),
    )

    # Time previously unseen exact parameters while reusing basis grids.
    for method in ("real", "fft"):
        for derivatives in (False, True):

            def coefficients(mu, method=method, derivatives=derivatives):
                return gaussian_sequences(
                    m, H, mu, SIGMA, method, derivatives=derivatives
                )

            # These are first calls for this workload; basis geometry can be warm.
            gaussian_sequences.cache_clear()
            first, first_time = timed(coefficients, 1, MU)
            first_values = np.column_stack([half[:, 0] for half in first])
            np.testing.assert_allclose(first_values, ref, atol=2e-11, rtol=0)
            means = iter(MU + np.arange(1, repeats + 1) * 1e-7)
            _, warm_time = timed(lambda means=means: coefficients(next(means)), repeats)
            info = gaussian_sequences.cache_info()
            assert info.misses == repeats + 1 and info.hits == 0
            report(
                m=m,
                experiment="production_coefficients_and_five_scores"
                if derivatives
                else "production_coefficients",
                method=method,
                first_seconds=first_time,
                warm_seconds=warm_time,
                distinct_parameter_points=info.misses,
                max_abs_error=float(np.max(abs(first_values - ref))),
            )


def compare_translation(m, repeats):
    log = LogLaguerre(m, H)
    rng = np.random.default_rng(1234)
    op = log.translation_operator(0.1)
    for rhs in (1, 32):
        x = rng.standard_normal(log.dim if rhs == 1 else (log.dim, rhs))
        # Both caches are constructed before timing repeated applications.
        dense = op.apply(x, "dense")
        transformed = op.apply(x, "fft")
        np.testing.assert_allclose(transformed, dense, atol=5e-13, rtol=5e-13)
        _, a = timed(op.apply, repeats, x, "dense")
        _, b = timed(op.apply, repeats, x, "fft")
        report(
            m=m,
            experiment="translation_action",
            rhs=rhs,
            dense_seconds=a,
            fft_seconds=b,
            fft_speedup=a / b,
            max_abs_error=float(np.max(np.abs(dense - transformed))),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("all", "coefficients", "translations"), default="all"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        type=int,
        help="Override the cutoffs for each selected case.",
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Median samples per timing."
    )
    args = parser.parse_args()
    if args.repeats < 1 or (args.modes and min(args.modes) < 2):
        parser.error("Require positive repeats and at least two modes per half-line.")
    if args.case in ("all", "coefficients"):
        for m in args.modes or (12, 24, 40, 64, 96, 128):
            compare_coefficients(m, args.repeats)
    if args.case in ("all", "translations"):
        for m in args.modes or (24, 64, 128, 256, 512, 1024):
            compare_translation(m, args.repeats)
