"""C.13 finite comparisons. Set single-threaded BLAS before starting Python."""

import argparse
import json
from functools import partial
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from joint_heston import Arguments, Engine, LogLaguerre, benchmark
from joint_heston.analytical.mobius import endpoint_factors, endpoint_kernel
from joint_heston.differentiation.real_jets import RealJet
from joint_heston.pricing.realspace import RealGenerator

from .benchmark_performance_v09 import joint


def timed(action, repeats=1):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        value = action()
        samples.append(perf_counter() - start)
    return value, median(samples)


def relative(x, reference):
    return float(np.linalg.norm(x - reference) / np.linalg.norm(reference))


def report(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def variance_solve(n):
    engine = Engine(benchmark(), n)
    args = Arguments(z=20j, omega=1)
    shift = 150 + 200j
    rng = np.random.default_rng(1311)
    f = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ref = None
    if n <= 32:

        def dense_solve():
            A = engine.operators(args)[1][0].dense()
            return solve(shift * np.eye(n * n) - A, f.ravel(order="F")).reshape(
                n, n, order="F"
            )

        ref, seconds = timed(dense_solve)
        report(case="dense_variance_solve", n=n, assembly_and_solve_seconds=seconds)
    for method in ("schur", "tridiagonal"):
        plan, setup = timed(partial(engine.variance_resolvent, args, method=method))
        solver, shift_setup = timed(partial(plan.shifted, shift))
        _, independent_time = timed(partial(solver.solve, f, independent=True), 3)
        v, elapsed = timed(partial(solver.solve, f), 3)
        error = relative(shift * v - plan.action(v), f)
        if error > 1e-11:
            raise ArithmeticError("Full variance residual failed")
        difference = None if ref is None else relative(v, ref)
        if difference is not None and difference > 1e-10:
            raise ArithmeticError(
                "Structured variance solution differs from dense reference"
            )
        report(
            case="variance_solve",
            n=n,
            method=method,
            setup_seconds=setup,
            shifted_setup_seconds=shift_setup,
            independent_seconds=independent_time,
            correlated_seconds=elapsed,
            relative_residual=error,
            dense_relative_difference=difference,
            iterations=solver.last_iterations,
        )


def derivative_kernel(n, m):
    p = benchmark()
    d, e = np.eye(19)[[14, 16]]
    results = []
    for method in ("taylor", "contour"):

        def run(method=method):
            g = RealGenerator(
                Engine(p, n),
                LogLaguerre(m, 12.0),
                "P",
                jump_nodes=24,
                propagation=method,
            )
            kernel = RealJet(g, d, e).kernel(0.025)
            return kernel.a, g.last_contour

        (values, diagnostics), elapsed = timed(run)
        if not results:
            results = values
        errors = [relative(v, ref) for v, ref in zip(values, results)]
        if max(errors) > 1e-10:
            raise ArithmeticError(
                "Shared return kernel derivative disagrees with Taylor"
            )
        report(
            case="shared_kernel",
            n=n,
            m=m,
            propagation=method,
            setup_and_action_seconds=elapsed,
            relative_errors=errors,
            shifted_nodes=diagnostics.node_evaluations if diagnostics else None,
        )


def endpoint_comparison(n):
    f = benchmark().factor1
    z, t = 20j, 0.04
    b, c = f.eta * z - f.kappa_p, z * (z - 1) / 2

    def product():
        left, diagonal, right, scalar = endpoint_factors(f, b, c, t, n)
        return scalar * (right * diagonal) @ left.T

    ref, factor_time = timed(product, 3)
    value, recurrence_time = timed(lambda: endpoint_kernel(f, b, c, t, n), 3)
    error = relative(value, ref)
    if error > 2e-12:
        raise ArithmeticError("Endpoint coefficient recurrence disagrees with factors")
    report(
        case="endpoint_kernel",
        n=n,
        factor_product_seconds=factor_time,
        recurrence_seconds=recurrence_time,
        relative_error=error,
    )


def woodbury_comparison(n, m, compare_assembled):
    """Time the full shifted direct generator, including the central solve."""
    rng = np.random.default_rng(13021)
    shape = (n * n * (2 * m - 1), 1)
    rhs = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    shift, tau = 5 + 3j, 0.025
    reference = None
    for method in (
        ("assembled", "matrix_free") if compare_assembled else ("matrix_free",)
    ):
        generator = RealGenerator(Engine(benchmark(), n), LogLaguerre(m, 8), "P")

        def setup(generator=generator, method=method):
            model = generator.canonical
            if method == "matrix_free":
                model = model.matrix_free
            return model.shifted(shift, tau)

        solver, setup_seconds = timed(setup)
        value, solve_seconds = timed(partial(solver.solve, rhs, rtol=1e-11))
        residual = np.linalg.norm(
            shift * value - tau * generator.raw_action(value) - rhs
        )
        residual /= np.linalg.norm(rhs)
        difference = relative(value, reference) if reference is not None else None
        if not np.isfinite(residual) or residual > 1.02e-11:
            raise ArithmeticError("Woodbury solve failed the native generator residual")
        if difference is not None and difference > 3e-11:
            raise ArithmeticError("Woodbury backends disagree")
        report(
            case="direct_woodbury",
            method=method,
            n=n,
            m=m,
            setup_seconds=setup_seconds,
            first_solve_seconds=solve_seconds,
            native_relative_residual=float(residual),
            assembled_relative_difference=difference,
            assembled_block_inverse_bytes=(2 * m - 1)
            * n**4
            * np.dtype(complex).itemsize,
        )
        reference = value


def calibration_comparison():
    names = ("log_lambda_p", "log_sigma_j", "log_kappa_q1", "log_scale2")
    d = np.array([0.4, -0.25, 0.8, 0.12])
    cal = joint()
    full, full_time = timed(lambda: cal.curvature(free=names, method="analytic").matrix)
    for method in ("taylor", "contour"):
        cal.filter_settings = dict(cal.filter_settings, propagation=method)
        result, elapsed = timed(lambda: cal.hessian_vector(d, free=names))
        error = relative(result, full @ d)
        if error > 1e-9:
            raise ArithmeticError("Hessian-vector discrepancy")
        report(
            case="joint_hvp",
            propagation=method,
            coordinates=names,
            full_taylor_hessian_seconds=full_time,
            hvp_seconds=elapsed,
            relative_error=error,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("all", "resolvents", "kernels", "endpoint", "calibration", "woodbury"),
        default="all",
    )
    args = parser.parse_args()
    if args.case in ("all", "resolvents"):
        for n in (8, 16, 24, 32, 48, 64):
            variance_solve(n)
    if args.case in ("all", "endpoint"):
        for n in (16, 64, 128):
            endpoint_comparison(n)
    if args.case in ("all", "kernels"):
        for n, m in ((4, 12), (5, 16), (6, 20)):
            derivative_kernel(n, m)
    if args.case in ("all", "calibration"):
        calibration_comparison()
    if args.case in ("all", "woodbury"):
        woodbury_comparison(6, 8, True)
        woodbury_comparison(24, 8, False)
