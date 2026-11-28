"""Compare conditional log-return characteristic functions at P and Q.

Run with one BLAS thread. Each timed sweep uses a fresh engine and visits
each frequency once. Engine construction, offline training and the refined
reference are outside the per-query timings.

Small backend comparison:
    python -m benchmarks.spectral.transform_methods --cutoffs 3 --reference-cutoffs 4 5 \
        --methods full --backends action dense schur tridiagonal contour --repeats 1
"""

import argparse
from functools import partial
from statistics import median
from time import perf_counter

import numpy as np

from joint_heston import Arguments, Engine, benchmark
from joint_heston.analytical import affine, bulk
from joint_heston.engine import TRANSFORM_BACKENDS
from joint_heston.model import coefficients

from .._timing import report

VARIANCE = (0.028, 0.018)
METHODS = ("full", "triangular", "continuum", "reduced")
HORIZONS = (
    ("15min", 15 / (365 * 24 * 60), (20, 150, 400), (10, 200, 450)),
    ("0.04yr", 0.04, (4, 20, 60), (2, 30, 72)),
)


def queries(frequencies):
    return [Arguments(z=1j * u, omega=w) for w in (0, 1) for u in frequencies]


def emit(case, name, args, values, times, reference, **fields):
    for arg, samples, (value, backend), ref in zip(
        args, zip(*times), values, reference
    ):
        report(
            case=case,
            horizon=name,
            measure="Q" if arg.omega else "P",
            frequency=arg.z.imag,
            backend=backend,
            seconds=median(samples),
            real=value.real,
            imag=value.imag,
            absolute_difference=float(abs(value - ref)),
            **fields,
        )


def sample(args, action):
    values, seconds = [], []
    for arg in args:
        start = perf_counter()
        value = action(arg)
        seconds.append(perf_counter() - start)
        values.append(value)
    return values, seconds


def reference_value(method, model, tau, arg):
    constant, loading = method(model, coefficients(model, arg), arg.p, tau)
    roots = np.sqrt(VARIANCE)
    exponent = loading @ VARIANCE if method is affine else roots @ loading @ roots
    return np.exp(constant + exponent), method.__name__


def transform_value(engine, tau, method, arg):
    result = engine.evaluate(arg, tau, VARIANCE, method)
    return result.value, result.backend


def run(
    cutoffs, rank, repeats, reference_cutoffs, methods=METHODS, backends=("action",)
):
    model = benchmark()
    for name, tau, frequencies, training in HORIZONS:
        args = queries(frequencies)
        refs = []
        for n in reference_cutoffs:
            engine = Engine(model, n)
            refs.append([engine.evaluate(a, tau, VARIANCE, "full") for a in args])
        for arg, lower, upper in zip(args, *refs):
            report(
                case="reference_refinement",
                horizon=name,
                measure="Q" if arg.omega else "P",
                frequency=arg.z.imag,
                cutoffs=reference_cutoffs,
                backends=[lower.backend, upper.backend],
                absolute_change=float(abs(lower.value - upper.value)),
            )

        reference = [result.value for result in refs[1]]
        for n in cutoffs:
            if "reduced" in methods:
                training_plan = [(a, tau) for a in queries(training)]
                engine = Engine(model, n, backend="action")
                start = perf_counter()
                basis = engine.train(training_plan, rank)
                report(
                    case="reduced_training",
                    horizon=name,
                    cutoff=n,
                    rank=basis[0].shape[1],
                    backend=engine.backend,
                    queries=len(training_plan),
                    seconds=perf_counter() - start,
                )
            for method in methods:
                for backend in backends:
                    times = []
                    for _ in range(repeats):
                        engine = Engine(model, n, backend=backend)
                        if method == "reduced":
                            engine.reduction = basis
                        values, seconds = sample(
                            args, partial(transform_value, engine, tau, method)
                        )
                        times.append(seconds)
                    emit(
                        "transform",
                        name,
                        args,
                        values,
                        times,
                        reference,
                        method=method,
                        requested_backend=backend,
                        cutoff=n,
                        repeats=repeats,
                    )

        for method in (affine, bulk):
            evaluate = partial(reference_value, method, model, tau)
            times = []
            for _ in range(repeats):
                values, seconds = sample(args, evaluate)
                times.append(seconds)
            emit(
                "reference_only",
                name,
                args,
                values,
                times,
                reference,
                method=method.__name__,
                repeats=repeats,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--reference-cutoffs", type=int, nargs=2, default=[48, 64])
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--methods",
        choices=METHODS,
        nargs="+",
        help="Default: all transform methods supported by every selected backend.",
    )
    parser.add_argument(
        "--backends", choices=TRANSFORM_BACKENDS, nargs="+", default=["action"]
    )
    options = parser.parse_args()
    if min(*options.cutoffs, options.rank, options.repeats) < 1:
        parser.error("Cutoffs, rank and repeats must be positive")
    lo, hi = options.reference_cutoffs
    if not max(options.cutoffs) < lo < hi:
        parser.error("Reference cutoffs must increase beyond all timed cutoffs")
    structured = bool(set(options.backends) - {"action", "dense"})
    if options.methods is None:
        options.methods = [m for m in METHODS if m != "reduced" or not structured]
    if "reduced" in options.methods and structured:
        parser.error("Reduced bases support the action and dense backends only")
    run(
        options.cutoffs,
        options.rank,
        options.repeats,
        options.reference_cutoffs,
        options.methods,
        options.backends,
    )
