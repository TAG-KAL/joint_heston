"""Post-fit numerical verification on independent finite discretizations.
A successful optimizer alone cannot authorize a calibrated numerical model.
The accepted status is empirical and deliberately separate from optimizer status.
"""

from dataclasses import dataclass

import numpy as np

from ..numerics.acceptance import NumericalAccuracyError
from ..spectral.laguerre import cutoff_setting, variance_cutoffs


@dataclass(frozen=True)
class ValidationPolicy:
    residual_tolerance: float = 0.05  # whitened price residual units
    log_evidence_tolerance: float = 0.02  # per observation, not total likelihood
    state_relative_tolerance: float = 0.03
    state_absolute_tolerance: float = 1e-5
    covariance_absolute_tolerance: float = 2e-6
    reject_signed_moments: bool = True
    max_cell_repair: float = 0.05
    max_grid_exit: float = 0.02
    max_grid_return_loss: float = 0.005
    max_positive_repair: float = 0.05

    def __post_init__(self):
        if (
            min(
                self.residual_tolerance,
                self.log_evidence_tolerance,
                self.state_relative_tolerance,
                self.state_absolute_tolerance,
                self.covariance_absolute_tolerance,
            )
            <= 0
        ):
            raise ValueError("Positive validation tolerances required")
        if any(
            not np.isfinite(x) or not 0 <= x <= 1
            for x in (
                self.max_cell_repair,
                self.max_grid_exit,
                self.max_grid_return_loss,
                self.max_positive_repair,
            )
        ):
            raise ValueError("Invalid probability repair/exit validation policy")


@dataclass(frozen=True)
class CalibrationVerification:
    status: str
    rows: tuple
    maximum_scaled_change: float
    notes: str = "Finite resolution checks, not true model correctness, continuum accuracy or statistical identification."


@dataclass(frozen=True)
class VerifiedCalibration:
    fit: object
    verification: CalibrationVerification

    @property
    def accepted(self):
        return (
            self.fit.success and self.verification.status == "REFINEMENT_TOLERANCE_MET"
        )

    def require(self):
        if not self.accepted:
            raise NumericalAccuracyError(
                "Calibration optimizer or independent finite validation did not pass",
                self,
            )
        return self.fit


def verify_calibration(cal, P=None, configurations=None, policy=ValidationPolicy()):
    from .calibration import JointCalibration

    P = cal.model if P is None else P
    data = cal.data
    ps = cal.pricing_settings
    fs = cal.filter_settings
    n = cal.n
    if configurations is None:
        if cal.filter_method not in ("laguerre",):
            raise ValueError(
                "Supply explicit positive-grid/particle independent refinement configurations"
            )
        n1, n2 = variance_cutoffs(n)
        configurations = []
        for lev in (1, 2):
            pn = {
                **ps,
                "log_modes": ps.get("log_modes", 20) + 4 * lev,
                "quad_nodes": ps.get("quad_nodes", 120) + 32 * lev,
                "jump_nodes": ps.get("jump_nodes", 48) + 8 * lev,
            }
            fn = {
                **fs,
                "log_modes": fs.get("log_modes", 20) + 4 * lev,
                "jump_nodes": fs.get("jump_nodes", 48) + 8 * lev,
            }
            configurations.append(
                {
                    "n": cutoff_setting((n1 + lev, n2 + lev)),
                    "pricing_settings": pn,
                    "filter_settings": fn,
                }
            )
        hi = configurations[-1]
        h1, h2 = variance_cutoffs(hi["n"])
        variance_checks = [h1 + 1] if h1 == h2 else [(h1 + 1, h2), (h1, h2 + 1)]
        configurations.extend(dict(hi, n=cutoff) for cutoff in variance_checks)
        configurations.append(
            dict(
                hi,
                pricing_settings={
                    **hi["pricing_settings"],
                    "log_scale": ps.get("log_scale", 6.0) * 1.2,
                },
                filter_settings={
                    **hi["filter_settings"],
                    "log_scale": fs.get("log_scale", 8.0) * 1.2,
                },
            )
        )
    configurations = tuple(configurations)
    if len(configurations) < 2:
        raise ValueError("At least two independent finite refinements required")
    base = {
        "n": n,
        "pricing_settings": ps,
        "filter_settings": fs,
        "filter_method": cal.filter_method,
        "particles": cal.particles,
        "substeps": cal.substeps,
        "seed": cal.seed,
        "strict_boundary": cal.chart.strict_boundary,
        "return_weight": cal.return_weight,
        "min_eigenvalue": cal.min_eigenvalue,
    }
    rows = []
    results = []
    for cfg in ({}, *configurations):
        opts = {**base, **cfg}
        try:
            ev = JointCalibration(P, data, **opts).evaluate(P)
            rows.append(
                {
                    "configuration": opts,
                    "objective": ev.loss,
                    "status": ev.diagnostics.get("filter_status", "STATIC"),
                    "diagnostics": ev.diagnostics,
                }
            )
            results.append(ev)
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            rows.append({"configuration": opts, "error": str(exc)})
            return CalibrationVerification(
                "CONVERGENCE_UNVERIFIED", tuple(rows), np.inf
            )
    # Compare every evaluated configuration to the last, including the original fit.
    # The user must calibrate at a resolution that is actually adequate, rather
    # than silently validating parameters at a different numerical objective.
    ref = results[-1]
    maxerr = 0.0
    ok = True

    def compare(x, y, tol):
        if x is None or y is None:
            return 0.0 if x is y else np.inf
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            return np.inf
        return float(np.max(abs(x - y) / tol)) if x.size else 0.0

    for row, r in zip(rows, results):
        e = max(
            compare(r.residuals, ref.residuals, policy.residual_tolerance),
            compare(r.log_evidence, ref.log_evidence, policy.log_evidence_tolerance),
        )
        if r.history is not None and ref.history is not None:
            for attr in ("filtered_means", "smoothed_means"):
                a = getattr(r.history, attr, None)
                b = getattr(ref.history, attr, None)
                e = max(
                    e,
                    compare(
                        a,
                        b,
                        policy.state_absolute_tolerance
                        + policy.state_relative_tolerance * np.abs(b)
                        if b is not None
                        else 1.0,
                    ),
                )
            for attr in ("filtered_covariances", "smoothed_covariances"):
                e = max(
                    e,
                    compare(
                        getattr(r.history, attr, None),
                        getattr(ref.history, attr, None),
                        policy.covariance_absolute_tolerance,
                    ),
                )
            if (
                policy.reject_signed_moments
                and r.diagnostics.get("filter_status") == "SIGNED_MOMENTS_WARNING"
            ):
                ok = False
            # Legacy unguarded grids are not accepted merely because their posterior normalizes.
            if (
                r.diagnostics.get("filter_status", "").startswith("POSITIVE_EULER_GRID")
                and r.diagnostics.get("maximum_variance_grid_exit_mass", 1.0)
                > policy.max_grid_exit
            ):
                ok = False
            if r.diagnostics.get("filter_status", "").startswith(
                "POSITIVE_GRID_EXIT_BUDGET_MET"
            ) and (
                max(
                    r.diagnostics.get("maximum_predictive_grid_exit", 1.0),
                    r.diagnostics.get("maximum_conditioned_grid_exit", 1.0),
                )
                > policy.max_grid_exit
                or r.diagnostics.get("maximum_predictive_return_loss", 1.0)
                > policy.max_grid_return_loss
            ):
                ok = False
            if (
                r.diagnostics.get("filter_status")
                in (
                    "CELL_LAGUERRE_REPAIR_BUDGET_MET",
                    "MARGINAL_CELL_REPAIR_BUDGET_MET",
                )
                and max(
                    r.diagnostics.get("maximum_predictive_cell_repair", 1.0),
                    r.diagnostics.get("maximum_conditioned_cell_repair", 1.0),
                )
                > policy.max_cell_repair
            ):
                ok = False
            if (
                r.diagnostics.get("filter_status") == "POSITIVE_REPAIRED_FINITE_KERNEL"
                and r.diagnostics.get("maximum_kernel_repair", 1.0)
                > policy.max_positive_repair
            ):
                ok = False
        row["scaled_change"] = e
        maxerr = max(maxerr, e)
    return CalibrationVerification(
        "REFINEMENT_TOLERANCE_MET" if ok and maxerr <= 1 else "CONVERGENCE_UNVERIFIED",
        tuple(rows),
        maxerr,
    )


def fit_verified(
    cal, *args, configurations=None, policy=ValidationPolicy(), strict=True, **kw
):
    fit = cal.fit(*args, **kw)
    report = verify_calibration(cal, fit.parameters, configurations, policy)
    out = VerifiedCalibration(fit, report)
    if strict:
        out.require()
    return out
