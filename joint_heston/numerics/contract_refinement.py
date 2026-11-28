"""Contract-specific empirical refinement, without silent clipping or tolerance claims."""

import numpy as np

from ..contracts.continuous import ContinuousBarrier
from ..contracts.extended import (
    American,
    ArithmeticAsian,
    ContinuousAsian,
    ContinuousLookback,
    DiscreteLookback,
    DiscreteVariance,
    VarianceOption,
)
from ..engine import Engine
from ..pricing.unified import PricingEngine
from ..spectral.laguerre import cutoff_setting
from .adaptive import AccuracyResult


def refine_contract(pricer, c, S, v, atol=1e-3, rtol=1e-3, levels=3, controls=None):
    """Refine spectral dimensions then independently refine contract-specific axes.
    This deliberately refuses to certify continuum accuracy from finite refinements.
    Controls are initial grids; levels>=3 tests at least two successive changes.
    """
    if atol <= 0 or rtol < 0 or levels < 3:
        raise ValueError("Positive tolerances and at least three levels required")
    E = pricer.engine
    settings = pricer.settings.copy()
    kwargs = dict(controls or {})
    m = settings.get("log_modes", 20)
    hist = []
    prev = None
    passes = 0
    diff = np.inf
    if isinstance(c, American):
        if kwargs.get("american_method", "penalty") in (
            "obstacle",
            "implicit",
            "lifted",
        ):
            kwargs.setdefault("exercise_steps", 16)
            kwargs.setdefault("collocation_points", 41)
            kwargs.setdefault("max_dim", 900)
        else:
            kwargs.setdefault("penalty", 100.0)
            kwargs.setdefault("max_dim", 1200)
    if isinstance(c, (ArithmeticAsian, ContinuousAsian)):
        kwargs.setdefault("event_nodes", 24)
    if (
        isinstance(c, (DiscreteVariance, VarianceOption))
        or isinstance(c, (ArithmeticAsian, ContinuousAsian))
        and kwargs.get(
            "asian_method",
            "accumulator" if "accumulator_nodes" in kwargs else "homogeneous",
        )
        == "accumulator"
    ):
        kwargs.setdefault("accumulator_nodes", 24)
    if isinstance(c, ContinuousAsian):
        kwargs.setdefault("fixings", 8)
    if isinstance(c, (DiscreteLookback, ContinuousLookback)):
        kwargs.setdefault("nodes", 12)
        kwargs.setdefault("upper_multiple", 3.0)
    if isinstance(c, (ContinuousBarrier, ContinuousLookback)):
        kwargs.setdefault("barrier_modes", m)
        kwargs.setdefault("barrier_nodes", max(100, 2 * m + 2))
        kwargs.setdefault("remote_width", 2.0)
    if isinstance(c, DiscreteVariance):
        kwargs.setdefault("return_nodes", 100)
        kwargs.setdefault("return_extent", 1.5)
    if (
        isinstance(c, VarianceOption)
        and kwargs.get("variance_jump_method", "analytic") == "quadrature"
    ):
        kwargs.setdefault("jump_nodes", 48)

    def run(n, m, k, axis, settings_overrides=None):
        opts = {**settings, "log_modes": m, **(settings_overrides or {})}
        p = PricingEngine(
            Engine(
                E.params, n, E.density_nodes, E.allow_unclassified, backend=E.backend
            ),
            **opts,
        )
        val = p.price(c, S, v, **k)
        detail = getattr(p, "last_american", getattr(p, "last_path", None))
        hist.append(
            {
                "axis": axis,
                "n": n,
                "log_modes": m,
                "controls": k.copy(),
                "value": val,
                "detail": detail,
            }
        )
        return val, detail

    for i in range(levels):
        shape = tuple(n + i * max(1, n // 3) for n in E.variance_shape)
        nn = cutoff_setting(shape)
        mm = m + i * max(4, m // 3)
        try:
            x, detail = run(nn, mm, kwargs, "spectral")
        except (ValueError, RuntimeError, FloatingPointError) as ex:
            hist.append({"axis": "spectral", "error": str(ex)})
            return AccuracyResult(
                prev,
                "CONVERGENCE_UNVERIFIED",
                tuple(hist),
                atol + (rtol * abs(prev) if prev is not None else 0),
                np.inf,
                "Requested refinement could not be completed.",
            )
        tol = atol + rtol * abs(x)
        diff = abs(x - prev) if prev is not None else np.inf
        passes = passes + 1 if diff <= tol else 0
        prev = x
    checks = []
    for key in (
        "penalty",
        "exercise_steps",
        "collocation_points",
        "event_nodes",
        "accumulator_nodes",
        "fixings",
        "nodes",
        "return_nodes",
        "jump_nodes",
        "barrier_modes",
        "barrier_nodes",
    ):
        if key in kwargs:
            checks.append((key, {**kwargs, key: kwargs[key] * 2}, {}))
    if "remote_width" in kwargs:
        checks.append(
            (
                "remote_width",
                {**kwargs, "remote_width": kwargs["remote_width"] * 1.5},
                {},
            )
        )
    if "upper_multiple" in kwargs and c.kind == "call":
        checks.append(
            (
                "lookback_tail",
                {**kwargs, "upper_multiple": kwargs["upper_multiple"] * 1.5},
                {},
            )
        )
    checks.extend(
        [
            ("log_scale", kwargs, {"log_scale": settings.get("log_scale", 6.0) * 1.15}),
            (
                "quadrature",
                kwargs,
                {
                    "quad_nodes": settings.get("quad_nodes", 120) * 2,
                    "jump_nodes": settings.get("jump_nodes", 48) * 2,
                },
            ),
        ]
    )

    def detail_ok(d, tol):
        if d is None:
            return True
        mass = "SIGNED_KERNEL" in getattr(d, "status", "")
        if getattr(d, "tail_indicator", 0.0) > (1e-3 if mass else tol):
            return False
        if (
            max(
                getattr(d, "sampled_obstacle_violation", 0.0),
                getattr(d, "sampled_upper_violation", 0.0),
                getattr(d, "validation_obstacle_violation", 0.0),
                getattr(d, "validation_upper_violation", 0.0),
                getattr(d, "holdout_violation", 0.0),
                getattr(d, "max_sample_violation", 0.0),
                getattr(d, "candidate_violation", 0.0),
            )
            > tol
        ):
            return False
        if (getattr(d, "refinement_change", 0.0) or 0.0) > tol:
            return False
        if (getattr(d, "time_refinement_change", 0.0) or 0.0) > tol:
            return False
        return not any(
            x in getattr(d, "status", "") for x in ("VIOLATION", "REFINEMENT_REQUIRED")
        )

    ok = passes >= 2 and detail_ok(detail, tol)
    worst = diff
    # Independent variance and log cutoffs: a joint increase can hide cancellation.
    n1, n2 = shape
    hi1, hi2 = (n + max(1, n // 3) for n in shape)
    variance_axes = (
        [("variance_modes", hi1, mm)]
        if n1 == n2
        else [("variance_modes_1", (hi1, n2), mm), ("variance_modes_2", (n1, hi2), mm)]
    )
    for axis, nn1, mm1 in [*variance_axes, ("log_modes", nn, mm + max(4, mm // 3))]:
        try:
            y, d = run(nn1, mm1, kwargs, axis)
            err = abs(x - y)
            worst = max(worst, err)
            ok &= err <= tol and detail_ok(d, tol)
        except (ValueError, RuntimeError, FloatingPointError) as ex:
            hist.append({"axis": axis, "error": str(ex)})
            ok = False
            worst = np.inf
    for axis, k, opts in checks:
        if axis == "barrier_modes":
            k = {
                **k,
                "barrier_nodes": max(k["barrier_nodes"], 2 * k["barrier_modes"] + 2),
            }
        try:
            y, d = run(nn, mm, k, axis, opts)
            err = abs(x - y)
            worst = max(worst, err)
            ok &= err <= tol and detail_ok(d, tol)
        except (ValueError, RuntimeError, FloatingPointError) as ex:
            hist.append({"axis": axis, "error": str(ex)})
            ok = False
            worst = np.inf
    from .acceptance import payoff_bounds

    lo, hi = payoff_bounds(c, E.params, S)
    if not np.isfinite(x) or x < lo - tol or x > hi + tol:
        ok = False
    return AccuracyResult(
        x,
        "REFINEMENT_TOLERANCE_MET" if ok else "CONVERGENCE_UNVERIFIED",
        tuple(hist),
        tol,
        float(worst),
        "Empirical per-axis refinement, tail/obstacle indicators; no continuum proof.",
    )
