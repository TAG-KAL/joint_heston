"""Check C.12 finite algebra and compare propagators on matched workloads.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Times are single runs with fresh engines and shared process-level basis caches.
"""

import argparse
import json
from dataclasses import asdict
from time import perf_counter

import numpy as np
from benchmark_fit_v09 import fit, synthetic_quotes
from benchmark_performance_v09 import FILTER, PRICING, V, joint
from scipy.linalg import block_diag, null_space

from joint_heston import (
    Arguments,
    DirectReturnFilter,
    Engine,
    LogLaguerre,
    Option,
    PricingEngine,
    benchmark,
)
from joint_heston.pricing.realspace import RealGenerator


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def _relative_error(actual, reference):
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def _check_algebra(errors):
    for quantity, error in errors.items():
        if not np.isfinite(error) or error > 2e-12:
            raise ArithmeticError(f"{quantity} relative error {error:g} exceeds 2e-12")


def log_algebra_comparison(m):
    h = 8.0
    log = LogLaguerre(m, h)
    normal = np.repeat([1.0, -1.0], m) / np.sqrt(2 * m)
    trial = null_space(normal[None])
    half = -h * (np.triu(np.ones((m, m)), 1) + np.eye(m) / 2)
    raw = block_diag(half, -half)
    gradients = raw @ trial
    dx = trial.T @ gradients
    dxx = -gradients.T @ gradients
    q = gradients.T @ normal
    defect = dx @ dx - np.outer(q, q) - dxx
    frequencies = np.linalg.eigvalsh(1j * dx)
    modes = log.from_modes(np.eye(log.dim))
    errors = {
        "first_derivative": _relative_error(log.D1, dx),
        "weak_second_derivative": _relative_error(log.D2, dxx),
        "rank_one_identity": float(np.linalg.norm(defect) / np.linalg.norm(dxx)),
        "differentiation_spectrum": _relative_error(
            np.sort((1j * log.frequencies).real), frequencies
        ),
        "weak_spectrum": _relative_error(
            np.sort(log.weak_spectrum), np.linalg.eigvalsh(-dxx)
        ),
        "ordered_eigenvectors": _relative_error(dx @ modes, modes * log.frequencies),
        "boundary_amplitudes": _relative_error(log.boundary_modes, modes.conj().T @ q),
    }
    _check_algebra(errors)
    report(
        experiment="raw_differentiation",
        m=m,
        log_scale=h,
        spectral_radius=float(np.max(abs(frequencies))),
        defect_max_abs_error=float(np.max(abs(defect))),
        relative_errors=errors,
    )
    if m == 64:
        op = log.gaussian_operator(-0.05, 0.12, 64)
        raw_jump = op.raw_matrix()
        J = trial.T @ raw_jump @ trial
        r = normal @ raw_jump @ trial
        c = trial.T @ raw_jump @ normal
        commutator = dx @ J - J @ dx
        singular = np.linalg.svd(commutator, compute_uv=False)
        errors = {
            "commutator_generators": _relative_error(
                np.outer(q, r) + np.outer(c, q), commutator
            ),
            "third_to_first_singular_value": float(singular[2] / singular[0]),
            "reconstructed_jump": _relative_error(
                op.cayley_matrix(), modes.conj().T @ J @ modes
            ),
        }
        _check_algebra(errors)
        report(
            experiment="jump_displacement",
            m=m,
            log_scale=h,
            mu=-0.05,
            sigma=0.12,
            jump_nodes=64,
            jump_matrix_rank=int(np.linalg.matrix_rank(J)),
            leading_commutator_singular_values=singular[:3].tolist(),
            relative_errors=errors,
        )


def canonical_algebra_comparison(measure):
    n, m = 4, 12
    engine = Engine(benchmark(), n)
    g = RealGenerator(engine, LogLaguerre(m, 8.0), measure, jump_nodes=64)
    canonical = g.canonical
    native = g.G.dense()
    unit = np.eye(g.size)
    # Independently evaluate the C.7 transform operator at every Cayley frequency.
    # Its jump scalar is the Gaussian transform of Y in the endpoint measure.
    omega = int(measure == "Q")
    variance_errors = []
    for z in g.log.frequencies:
        reference = engine.operators(Arguments(z=z, omega=omega))[1][0].dense()
        jump = g.lam * np.expm1(g.mu * z + 0.5 * engine.params.sigma_j**2 * z**2)
        transform = canonical.polynomial(z) + jump * np.eye(canonical.n)
        variance_errors.append(_relative_error(transform, reference))
    errors = {
        "generator": _relative_error(canonical.action(unit), native),
        "adjoint": _relative_error(canonical.action(unit, adjoint=True), native.T),
        "maximum_transform_error": max(variance_errors),
    }
    _check_algebra(errors)
    report(
        experiment="canonical_reconstruction",
        n=n,
        m=m,
        measure=measure,
        jump_nodes=64,
        native_columns=g.size,
        relative_errors=errors,
    )


def kernel_comparison(n, m):
    tau, observed_return = 0.025, 0.01

    def make_filter(propagation, method):
        return DirectReturnFilter(
            Engine(benchmark(), n),
            log_modes=m,
            log_scale=12,
            jump_nodes=24,
            propagation=propagation,
            observation_method=method,
        )

    # Warm the shared basis caches once; time each filter and its first propagation.
    warm = make_filter("taylor", "directed")
    posterior = np.kron(*warm.engine.evaluation(V)[::-1])
    for propagation, method in (
        ("taylor", "kernel"),
        ("contour", "kernel"),
        ("taylor", "directed"),
    ):
        start = perf_counter()
        filt = make_filter(propagation, method)
        setup = perf_counter() - start
        if method == "kernel":
            result = filt.kernel(tau)
        else:
            result = filt.observation_action(observed_return, tau, posterior)
        total = perf_counter() - start
        if propagation == "taylor" and method == "kernel":
            reference_kernel = result
            reference_action = np.einsum(
                "i,ikj,k->j", posterior, result, filt.log.values(-observed_return)
            )
            baseline = total
        reference = reference_kernel if method == "kernel" else reference_action
        delta = result - reference
        rel_error = float(np.linalg.norm(delta) / np.linalg.norm(reference))
        if rel_error > 1e-10 or not np.isfinite(rel_error):
            raise ArithmeticError(
                f"Observation comparison failed at N={n}, M={m}: {rel_error:g}"
            )
        fields = {}
        if method == "kernel":
            fields["full_kernel_speedup"] = baseline / total
        if filt.generator.last_contour is not None:
            fields["contour"] = asdict(filt.generator.last_contour)
        report(
            n=n,
            m=m,
            propagation=propagation,
            observation=method,
            filter_construction_seconds=setup,
            total_seconds=total,
            result_entries=result.size,
            relative_l2_error=rel_error,
            max_abs_error=float(np.max(np.abs(delta))),
            **fields,
        )


def jump_comparison():
    # All three fits see exactly the same Hermite-generated observations.
    quotes = synthetic_quotes()
    names = ("log_lambda_q", "log_sigma_j")
    previous = {}
    for method in ("hermite", "real", "fft"):
        pricing = dict(PRICING, jump_method=method)
        cal = joint()
        cal.pricing_settings = pricing
        cal.filter_settings = dict(FILTER, jump_method=method)
        start = perf_counter()
        price = PricingEngine(Engine(cal.model, 3), **pricing).price(
            Option(100, 0.25, "put"), 100, V
        )
        ev = cal.evaluate()
        _, scores, grad = cal.analytic_jacobian(free=names)
        hessian = cal.curvature(free=names, method="analytic").matrix
        joint_seconds = perf_counter() - start
        start = perf_counter()
        kappa, intensity, objective, nfev, njev = fit(quotes, pricing)
        fit_seconds = perf_counter() - start
        values = {
            "price": price,
            "loss": ev.loss,
            "log_likelihood": ev.log_likelihood,
            "scores": scores,
            "gradient": grad,
            "hessian": hessian,
            "kappa_q1": kappa,
            "lambda_q": intensity,
            "fit_objective": objective,
        }
        for ref, reference in previous.items():
            differences = {
                k: float(np.max(np.abs(np.asarray(v) - reference[k])))
                for k, v in values.items()
            }
            report(
                jump_method=method,
                reference=ref,
                maximum_absolute_differences=differences,
            )
            if ref == "real" and method == "fft":
                for key, value in values.items():
                    np.testing.assert_allclose(
                        value, reference[key], rtol=1e-10, atol=2e-10, err_msg=key
                    )
        report(
            jump_method=method,
            coordinates=names,
            joint_seconds=joint_seconds,
            fit_seconds=fit_seconds,
            nfev=int(nfev),
            njev=int(njev),
            **{k: np.asarray(v).tolist() for k, v in values.items()},
        )
        previous[method] = values


def calibration_comparison():
    """Compare propagators at one fixed Hermite law, including optimizer calls."""
    quotes = synthetic_quotes()
    names = ("log_lambda_q", "log_sigma_j")
    baseline = None
    for propagation in ("taylor", "contour"):
        cal = joint()
        cal.pricing_settings = dict(PRICING, propagation=propagation)
        cal.filter_settings = dict(FILTER, propagation=propagation)
        start = perf_counter()
        jac, scores, gradient = cal.analytic_jacobian(free=names)
        jac_seconds = perf_counter() - start
        start = perf_counter()
        curvature = cal.curvature(free=names, method="analytic")
        hessian_seconds = perf_counter() - start
        start = perf_counter()
        kappa, intensity, loss, nfev, njev = fit(quotes, cal.pricing_settings)
        fit_seconds = perf_counter() - start
        values = (jac, scores, gradient, curvature.matrix, [kappa, intensity], loss)
        if baseline is None:
            baseline = values
        for result, reference in zip(values, baseline):
            np.testing.assert_allclose(result, reference, rtol=1e-9, atol=1e-10)
        report(
            propagation=propagation,
            jump_method="hermite",
            variance_cutoff=cal.n,
            log_modes=PRICING["log_modes"],
            coordinates=names,
            jacobian_seconds=jac_seconds,
            hessian_seconds=hessian_seconds,
            fit_seconds=fit_seconds,
            jacobian_max_difference=float(np.max(abs(jac - baseline[0]))),
            hessian_max_difference=float(np.max(abs(curvature.matrix - baseline[3]))),
            kappa_q1=kappa,
            lambda_q=intensity,
            fit_objective=loss,
            nfev=nfev,
            njev=njev,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("all", "algebra", "kernel", "jumps", "calibration"),
        default="all",
    )
    parser.add_argument(
        "--kernel",
        nargs=2,
        type=int,
        action="append",
        metavar=("N", "M"),
        help="Repeat for each kernel size. Default: 4 12, 6 20, 8 24.",
    )
    args = parser.parse_args()
    if args.case in ("all", "algebra"):
        for m in (12, 24, 40, 60, 64, 96):
            log_algebra_comparison(m)
        for measure in ("P", "Q"):
            canonical_algebra_comparison(measure)
    if args.case in ("all", "kernel"):
        for n, m in args.kernel or [(4, 12), (6, 20), (8, 24)]:
            kernel_comparison(n, m)
    if args.case in ("all", "jumps"):
        jump_comparison()
    if args.case in ("all", "calibration"):
        calibration_comparison()
