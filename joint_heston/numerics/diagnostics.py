"""Empirical refinement and arbitrage diagnostics; do not silently clip prices."""

import numpy as np

from ..engine import Engine
from ..pricing.options import OptionPricer


def option_refinement(P, contract, S, v, levels, atol=0.005, rtol=1e-4):
    history = []
    prev = None
    for n, settings in levels:
        pr = OptionPricer(Engine(P, n), **settings)
        value = pr.price(contract, S, v)
        change = None if prev is None else abs(value - prev)
        history.append({"n": n, "settings": settings, "value": value, "change": change})
        prev = value
    if not history:
        raise ValueError("No refinement levels")
    change = history[-1]["change"]
    passed = change is not None and change <= atol + rtol * abs(prev)
    return {
        "value": prev,
        "history": history,
        "status": "REFINEMENT_TOLERANCE_MET" if passed else "CONVERGENCE_UNVERIFIED",
    }


def call_surface_diagnostics(P, S, T, strikes, calls, tol=1e-6):
    k = np.asarray(strikes, float)
    c = np.asarray(calls, float)
    if (
        len(k) < 2
        or k.shape != c.shape
        or np.any(np.diff(k) <= 0)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Invalid strike surface")
    low = np.maximum(0, S * np.exp(-P.q * T) - k * np.exp(-P.r * T))
    hi = S * np.exp(-P.q * T)
    slopes = np.diff(c) / np.diff(k)
    return {
        "lower_violation": float(max(0, np.max(low - c))),
        "upper_violation": float(max(0, np.max(c - hi))),
        "monotonicity_violation": float(max(0, np.max(slopes))),
        "convexity_violation": float(max(0, -np.min(np.diff(slopes))))
        if len(slopes) > 1
        else 0.0,
        "vertical_spread_violation": float(max(0, -np.exp(-P.r * T) - min(slopes))),
        "tolerance": tol,
        "passed": bool(
            np.all(c >= low - tol)
            and np.all(c <= hi + tol)
            and np.all(slopes <= tol)
            and np.all(slopes >= -np.exp(-P.r * T) - tol)
            and np.all(np.diff(slopes) >= -tol)
        ),
    }
