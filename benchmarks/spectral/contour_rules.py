"""Compare C.12 parabolic contour rules on the complete real return kernel.

Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 before Python.
The default experiments use h=12, 24 Hermite marks, tau=0.025 and alpha=5.
The research notes omit the fixed-grid extent. This experiment uses U=3.45
on every rule. A fixed node count includes both endpoints on [0,U]. Complex
conjugacy accounts for the other half of the contour.
"""

import argparse
import json
from dataclasses import asdict
from inspect import signature
from time import perf_counter
from weakref import WeakSet

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erfc

from joint_heston import Engine, LogLaguerre, benchmark
from joint_heston.numerics.structured_exponential import contour_action
from joint_heston.pricing.realspace import RealGenerator


class MeasuredShifts:
    """Track actual factor construction without extending any factor's lifetime."""

    def __init__(self, generator):
        self.generator = generator
        self.seen = WeakSet()
        self.reset_counts()

    def reset_counts(self):
        self.nodes = self.factorizations = 0
        self.factor_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.generator, name)

    def shifted(self, *args):
        start = perf_counter()
        factor = self.generator.shifted(*args)
        elapsed = perf_counter() - start
        self.nodes += 1
        if factor not in self.seen:
            self.seen.add(factor)
            self.factorizations += 1
            self.factor_seconds += elapsed
        return factor


def reference_errors(actual, reference, atol, rtol):
    error = actual - reference
    budget = atol + rtol * np.linalg.norm(reference, axis=0)
    reference_norm = np.linalg.norm(reference)
    return {
        "reference_relative_frobenius": (
            float(np.linalg.norm(error) / reference_norm) if reference_norm else None
        ),
        "maximum_absolute_error": float(np.max(np.abs(error))),
        "maximum_column_error_over_budget": float(
            np.max(np.linalg.norm(error, axis=0) / budget)
        ),
    }


def fixed_contour_experiment(
    G, time, seed, reference, *, nodes, alpha, extent, rtol, atol
):
    """Measure a fixed trapezoid against an independent exponential action.

    Returns diagnostics only. The fixed rule supplies no quadrature error
    estimate and cannot be selected for production propagation.
    """
    if not isinstance(nodes, int) or nodes < 2 or extent < 1 or alpha <= 0:
        raise ValueError("Expected at least two nodes and a finite positive contour")
    if (
        not np.isfinite([time, alpha, extent, atol, rtol]).all()
        or time <= 0
        or min(atol, rtol) <= 0
    ):
        raise ValueError("Invalid fixed-rule parameters")
    seed, reference = np.asarray(seed), np.asarray(reference)
    if (
        seed.ndim != 2
        or seed.shape != reference.shape
        or seed.shape[0] != G.shape[0]
        or not np.isrealobj(seed)
        or not np.isfinite(reference).all()
        or not np.isfinite(seed).all()
    ):
        raise ValueError(
            "An independent reference with matching finite kernel columns is required"
        )
    beta = G.enclosure(time, alpha)
    if not np.isfinite(beta) or beta >= alpha:
        raise ArithmeticError("Fixed contour failed the numerical-range enclosure")
    gap = alpha - beta
    # Exact Gaussian integral of (1+u^2) exp(-alpha*u^2) on [U,infinity).
    gaussian = np.sqrt(np.pi / alpha) * erfc(np.sqrt(alpha) * extent) / 2
    tail = (1 + 1 / (2 * alpha)) * gaussian + extent * np.exp(-alpha * extent**2) / (
        2 * alpha
    )
    tail *= 2 * alpha * np.exp(alpha) / (np.pi * gap)
    tail_bounds = tail * np.linalg.norm(seed, axis=0)
    modes = G.modes(seed)
    total = np.zeros_like(modes)
    solve_bounds = np.zeros(seed.shape[-1])
    step = extent / (nodes - 1)
    for j, u in enumerate(np.linspace(0.0, extent, nodes)):
        shift = alpha * (1 + 1j * u) ** 2
        weight = step * 2 * alpha * (1 + 1j * u) * np.exp(shift) / np.pi
        if j in (0, nodes - 1):
            weight *= 0.5
        x, residual = G.shifted(shift, time, False).solve_modes(modes)
        total += weight * x
        solve_bounds += abs(weight) * np.hypot(1, u) / gap * residual
    actual = G.native(total).real
    errors = reference_errors(actual, reference, atol, rtol)
    budget = atol + rtol * np.linalg.norm(reference, axis=0)
    return {
        "rule": "fixed_trapezoid_research",
        "half_intervals": nodes - 1,
        "node_evaluations": nodes,
        "alpha": alpha,
        "extent": extent,
        "beta": float(beta),
        "tail_bound": float(tail_bounds.max()),
        "solve_bound": float(solve_bounds.max()),
        "passes_reference_and_bounds": bool(
            errors["maximum_column_error_over_budget"] <= 1
            and np.all(solve_bounds + tail_bounds <= budget)
        ),
        **errors,
    }


def make_generator(n, m):
    return RealGenerator(
        Engine(benchmark(), n), LogLaguerre(m, 12.0), "P", jump_nodes=24
    )


def print_record(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def compare_contours(n, m, *, time=0.025, alpha=5.0, extent=3.45, runs=2):
    rtol, atol = 1e-10, 1e-13
    common = {
        "n": n,
        "m": m,
        "time": time,
        "log_scale": 12.0,
        "jump_nodes": 24,
        "rtol": rtol,
        "atol": atol,
    }
    if runs < 1:
        raise ValueError("At least one action required")
    # Evaluate the Taylor action directly. Its filter-level output cache
    # would turn a subsequent kernel request into a dictionary lookup.
    start = perf_counter()
    native = make_generator(n, m)
    seed = np.kron(native.log.values(0.0)[:, None], np.eye(n * n))
    native.G.operator()
    setup = perf_counter() - start
    reference_seconds = []
    for _ in range(runs):
        start = perf_counter()
        reference = native.exponential(seed, time)
        reference_seconds.append(perf_counter() - start)
    baseline = setup + sum(reference_seconds)
    print_record(
        **common,
        rule="native_taylor",
        generator_and_operator_setup_seconds=setup,
        action_seconds=reference_seconds,
        total_seconds=baseline,
        amortized_seconds_per_action=baseline / runs,
    )
    # Each rule starts with its own empty shift cache, then reuses that cache
    # across its requested runs. The reference verification is included in
    # each contour time and the independent Taylor run is timed separately.
    for rule in (12, 20, "nested", "adaptive"):
        start = perf_counter()
        canonical = MeasuredShifts(make_generator(n, m).canonical)
        canonical.enclosure(time, alpha)
        setup = perf_counter() - start
        measurements = []
        for _ in range(runs):
            canonical.reset_counts()
            start = perf_counter()
            try:
                if isinstance(rule, int):
                    diagnostics = fixed_contour_experiment(
                        canonical,
                        time,
                        seed,
                        reference,
                        nodes=rule,
                        alpha=alpha,
                        extent=extent,
                        atol=atol,
                        rtol=rtol,
                    )
                else:
                    value, info = contour_action(
                        canonical,
                        time,
                        seed[None],
                        alpha=alpha,
                        extent=extent,
                        rule=rule,
                        atol=atol,
                        rtol=rtol,
                    )
                    errors = reference_errors(value[0], reference, atol, rtol)
                    if not errors["maximum_column_error_over_budget"] <= 1:
                        raise AssertionError(
                            f"{rule} failed the independent Taylor comparison"
                        )
                    diagnostics = {
                        **asdict(info),
                        **errors,
                        "passes_reference_and_bounds": True,
                    }
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                diagnostics = {
                    "rule": "fixed_trapezoid_research"
                    if isinstance(rule, int)
                    else rule,
                    "passes_reference_and_bounds": False,
                    "rejection": str(exc),
                    "extent": extent,
                    "alpha": alpha,
                    "node_evaluations": canonical.nodes,
                }
            elapsed = perf_counter() - start
            if canonical.nodes != diagnostics["node_evaluations"]:
                raise AssertionError(
                    "Contour node count disagrees with measured shift requests"
                )
            measurements.append(
                {
                    "elapsed_seconds": elapsed,
                    "new_shift_factorizations": canonical.factorizations,
                    "shift_factorization_seconds": canonical.factor_seconds,
                    **diagnostics,
                }
            )
            if "rejection" in diagnostics:
                break
        total = setup + sum(run["elapsed_seconds"] for run in measurements)
        verified = all(run["passes_reference_and_bounds"] for run in measurements)
        print_record(
            **common,
            rule=diagnostics["rule"],
            measurements=measurements,
            generator_and_enclosure_setup_seconds=setup,
            total_seconds=total,
            amortized_seconds_per_action=total / len(measurements),
            verified_speedup_including_setup=baseline / total if verified else None,
            verified_first_action_speedup_including_setup=(
                (baseline - sum(reference_seconds[1:]))
                / (setup + measurements[0]["elapsed_seconds"])
                if verified
                else None
            ),
        )


def compare_gmres(n, m, shift=2 + 1j):
    """Compare one unscaled shifted solve on the same Cayley operator and RHS."""
    start = perf_counter()
    real = make_generator(n, m)
    G = real.canonical
    setup = perf_counter() - start
    shape = (G.d, G.n, 1)
    rng = np.random.default_rng(12)
    b = rng.standard_normal(G.shape[0]) + 1j * rng.standard_normal(G.shape[0])
    rhs = G.modes(b).ravel()

    def action(x):
        return shift * x - G.mode_action(x.reshape(shape)).ravel()

    A = LinearOperator(G.shape, matvec=action, dtype=complex)
    relative = {"rtol" if "rtol" in signature(gmres).parameters else "tol": 1e-10}
    for preconditioned in (False, True):
        factor_seconds = 0.0
        M = None
        if preconditioned:
            start = perf_counter()
            factor = G.shifted(shift)
            M = LinearOperator(
                G.shape,
                matvec=lambda x, factor=factor: factor.precondition(
                    x.reshape(shape)
                ).ravel(),
                dtype=complex,
            )
            factor_seconds = perf_counter() - start
        history = []
        start = perf_counter()
        x, info = gmres(
            A,
            rhs,
            M=M,
            callback=history.append,
            callback_type="pr_norm",
            atol=0.0,
            **relative,
        )
        elapsed = perf_counter() - start
        value = G.native(x.reshape(shape)).ravel()
        residual = np.linalg.norm(
            shift * value - real.G.action(value) - b
        ) / np.linalg.norm(b)
        if info or not residual <= 1e-10:
            raise ArithmeticError("GMRES failed the native tensor residual check")
        print_record(
            n=n,
            m=m,
            method="gmres",
            preconditioned=preconditioned,
            shift=[shift.real, shift.imag],
            iterations=len(history),
            generator_setup_seconds=setup,
            preconditioner_setup_seconds=factor_seconds,
            solve_seconds=elapsed,
            native_relative_residual=float(residual),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel", type=int, nargs=2, action="append", metavar=("N", "M")
    )
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--extent", type=float, default=3.45)
    parser.add_argument(
        "--case", choices=("contours", "gmres", "all"), default="contours"
    )
    args = parser.parse_args()
    for n, m in args.kernel or [(4, 12), (6, 20), (8, 24)]:
        if args.case in ("contours", "all"):
            compare_contours(n, m, extent=args.extent, runs=args.runs)
        if args.case in ("gmres", "all"):
            compare_gmres(n, m)
