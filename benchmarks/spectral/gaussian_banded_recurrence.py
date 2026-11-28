"""C.13 Gaussian recurrence, derivative guards and repeated-parameter timings."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import eval_laguerre

from joint_heston.spectral.gaussian_banded import gaussian_banded_half
from joint_heston.spectral.log_algebra import gaussian_sequences


def reference(count, scale, mu, sigma):
    degrees = np.arange(count)
    lower = max(-18.0, -mu / sigma)
    if lower >= 18.0:
        return np.zeros((count, 6))

    def integrand(z):
        x = scale * (mu + sigma * z)
        basis = eval_laguerre(degrees, x) * np.exp(-(x + z * z) / 2)
        scores = [1.0, z, z * z - 1, z * z - 1, z * (z * z - 3), z**4 - 5 * z * z + 2]
        return basis[:, None] * scores / np.sqrt(2 * np.pi)

    return quad_vec(integrand, lower, 18.0, epsrel=2e-14, epsabs=3e-15)[0]


def compare_methods(m, repeats):
    h, mu, sigma = 8.0, -0.05, 0.12
    ref = np.array(
        [
            reference(2 * m, h, sign * mu, sigma) * [1, sign, 1, 1, sign, 1]
            for sign in (1, -1)
        ]
    )
    units = np.array([1, sigma, sigma, sigma**2, sigma**2, sigma**2])
    for derivatives in (False, True):
        _, diag = gaussian_banded_half(2 * m, h, mu, sigma, derivatives=derivatives)
        for method in ("banded", "real", "fft"):
            # Warm numerical geometry; each timed evaluation gets a new mean.
            gaussian_sequences.cache_clear()
            pair = np.asarray(
                gaussian_sequences(m, h, mu, sigma, method, derivatives=derivatives)
            )
            k = pair.shape[-1]
            error = np.max(abs(pair * units[:k] - ref[:, :, :k]), axis=(0, 1))
            if not np.all(error < 1e-12):
                raise ArithmeticError(
                    f"Gaussian {method} failed independent integration"
                )
            samples = []
            for j in range(repeats):
                start = perf_counter()
                gaussian_sequences(
                    m, h, mu + (j + 1) * 1e-5, sigma, method, derivatives=derivatives
                )
                samples.append(perf_counter() - start)
            print(
                json.dumps(
                    {
                        "case": "coefficient_sequences",
                        "modes": m,
                        "method": method,
                        "columns": k,
                        "median_seconds": median(samples),
                        "evaluations": repeats,
                        "dimensionless_max_errors": error.tolist(),
                        **(
                            {"positive_half_cutoff": diag.cutoff}
                            if method == "banded"
                            else {}
                        ),
                    }
                )
            )


def stress():
    for mu, sigma, h in [
        (0.15, 0.25, 8),
        (-0.15, 0.08, 8),
        (0.0, 0.12, 16),
        (0.05, 0.25, 24),
        (0.50, 0.03, 8),
        (0.0, 0.005, 8),
        (0.50, 0.005, 8),
    ]:
        m = 40
        ref = reference(2 * m, h, mu, sigma)
        result = {"case": "stress", "modes": m, "mu": mu, "sigma": sigma, "scale": h}
        try:
            values, diag = gaussian_banded_half(2 * m, h, mu, sigma, derivatives=True)
            result.update(
                cutoff=diag.cutoff,
                resolved_by="banded",
                dimensionless_tail_bounds=diag.tail_bound,
                dimensionless_seed_residuals=diag.seed_residual,
            )
        except ArithmeticError as exc:
            values = gaussian_sequences(m, h, mu, sigma, "banded")[0]
            result.update(resolved_by="real_fallback", rejection=str(exc))
        units = [1, sigma, sigma, sigma**2, sigma**2, sigma**2]
        errors = np.max(abs(values * units - ref), axis=0)
        if not np.all(errors < 1e-12):
            raise ArithmeticError("Gaussian stress comparison failed")
        print(json.dumps(dict(result, dimensionless_max_errors=errors.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, nargs="+", default=[12, 40, 96, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", choices=["all", "methods", "stress"], default="all")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.modes) < 1:
        parser.error("Modes and repeats must be positive")
    if args.case in ("all", "methods"):
        for modes in args.modes:
            compare_methods(modes, args.repeats)
    if args.case in ("all", "stress"):
        stress()
