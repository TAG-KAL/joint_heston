"""Independent filter verification. Match per-observation likelihoods and
state/covariance estimates, not just total likelihood or normalized weights.
Supplied configurations may use different methods. No calibration is run.
"""

from dataclasses import dataclass

import numpy as np

from ..engine import Engine
from ..spectral import stationary
from .cell_laguerre import CellLaguerreFilter
from .direct_filter import DirectReturnFilter
from .guarded_grid import GuardedGridFilter
from .smoothing import quote_operator


@dataclass(frozen=True)
class FilterRefinement:
    status: str
    history: tuple
    maximum_scaled_change: float
    result: object
    notes: str = "Empirical filtering comparison. No claim of intrinsic Galerkin positivity or continuum error."


def refine_filter(
    params,
    returns,
    durations,
    configurations,
    initial_variance=None,
    quote_loglikelihood=None,
    log_tolerance=0.02,
    mean_atol=1e-5,
    mean_rtol=0.03,
    cov_atol=2e-6,
    repair_budget=0.05,
    exit_budget=0.02,
):
    cfgs = tuple(configurations)
    if (
        len(cfgs) < 3
        or min(log_tolerance, mean_atol, cov_atol, repair_budget, exit_budget) <= 0
        or mean_rtol < 0
    ):
        raise ValueError(
            "At least three configurations and positive tolerances required"
        )
    rows = []
    results = []
    good = True
    for cfg in cfgs:
        cfg = dict(cfg)
        method = cfg.pop("method", "laguerre")
        n = cfg.pop("n", 4)
        E = Engine(params, n)
        try:
            if method == "laguerre":
                F = DirectReturnFilter(E, **cfg)
                p = (
                    stationary(params, n)[0].ravel(order="F")
                    if initial_variance is None
                    else np.outer(*E.evaluation(initial_variance)).ravel(order="F")
                )
                updates = {
                    i: quote_operator(E, cb)
                    for i, cb in (quote_loglikelihood or {}).items()
                }
                H = F.smooth(returns, durations, p, updates)
                if initial_variance is not None:
                    from dataclasses import replace

                    m = H.smoothed_means.copy()
                    c = H.smoothed_covariances.copy()
                    m[0] = initial_variance
                    c[0] = 0
                    H = replace(H, smoothed_means=m, smoothed_covariances=c)
                ok = H.status != "SIGNED_MOMENTS_WARNING"
            elif method in ("guarded_grid", "cell_laguerre", "marginal_cells"):
                from .marginal_cells import MarginalCellLaguerreFilter

                cls = {
                    "guarded_grid": GuardedGridFilter,
                    "cell_laguerre": CellLaguerreFilter,
                    "marginal_cells": MarginalCellLaguerreFilter,
                }[method]
                if method == "guarded_grid":
                    cfg.setdefault("include", initial_variance)
                F = cls(E, **cfg)
                p = (
                    F.stationary(np.broadcast_to(durations, np.shape(returns))[0])
                    if initial_variance is None
                    else F.initial(initial_variance)
                )
                H = F.run(returns, durations, p, quote_loglikelihood)
                ok = True
                for d in H.diagnostics:
                    if method == "guarded_grid":
                        ok &= (
                            max(
                                d.predictive_variance_exit,
                                d.conditioned_variance_exit,
                                d.predictive_return_loss,
                            )
                            <= exit_budget
                        )
                    else:
                        ok &= (
                            max(d.predictive_repair_l1, d.conditioned_repair_l1)
                            <= repair_budget
                        )
            else:
                raise ValueError("Unknown refinement method")
            good &= ok
            rows.append(
                {
                    "method": method,
                    "n": n,
                    "settings": cfg,
                    "log_likelihood": H.log_likelihood,
                    "status": H.status,
                    "guard_passed": bool(ok),
                    "diagnostics": getattr(H, "diagnostics", ()),
                }
            )
            results.append(H)
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as e:
            rows.append({"method": method, "n": n, "settings": cfg, "error": str(e)})
            return FilterRefinement(
                "CONVERGENCE_UNVERIFIED",
                tuple(rows),
                np.inf,
                results[-1] if results else None,
            )

    # Ignore time-zero cell reconditioning in comparison of future estimates.
    def difference(a, b, tol):
        a = np.asarray(a)
        b = np.asarray(b)
        return (
            float(np.max(abs(a - b) / tol))
            if a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            else np.inf
        )

    ref = results[-1]
    worst = 0.0
    for H, row in zip(results, rows):
        err = difference(H.log_evidence, ref.log_evidence, log_tolerance)
        for attr in ("filtered_means", "smoothed_means"):
            x = getattr(H, attr)[1:]
            y = getattr(ref, attr)[1:]
            err = max(err, difference(x, y, mean_atol + mean_rtol * abs(y)))
        for attr in ("filtered_covariances", "smoothed_covariances"):
            err = max(
                err, difference(getattr(H, attr)[1:], getattr(ref, attr)[1:], cov_atol)
            )
        row["maximum_scaled_change"] = err
        worst = max(worst, err)
    return FilterRefinement(
        "REFINEMENT_TOLERANCE_MET" if good and worst <= 1 else "CONVERGENCE_UNVERIFIED",
        tuple(rows),
        worst,
        ref,
    )
