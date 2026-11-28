"""Nonlinear margin-aware discrete position optimizer on common scenarios.
Exact enumeration on a bounded lot lattice when affordable; otherwise a
budgeted deterministic multistart pattern search. No convexity assumption
about liquidation, netting or the risk objective. No global claim for search.
"""

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np

from .cross_margin import CandidateResult, select_cross_margin


@dataclass(frozen=True)
class LotOptimization:
    best: CandidateResult | None
    candidates: tuple
    lattice_size: int
    evaluations: int
    status: str
    holdout: CandidateResult | None = None
    notes: str = "Finite common-scenario objective; exact only when every lattice position has been evaluated. Holdout risk is a separate empirical check."


def optimize_cross_margin(
    legs,
    wallets,
    marks,
    times,
    conversion,
    position_bounds,
    lot_sizes,
    *,
    max_evaluations=500,
    risk_aversion=1.0,
    max_liquidation=0.05,
    max_es=None,
    turnover_costs=None,
    funding_rates=None,
    funding_mask=None,
    holdout=None,
    **kwargs,
):
    legs = tuple(legs)
    wallets = tuple(wallets)
    n = len(legs)
    bounds = np.asarray(position_bounds, float)
    lot = np.asarray(lot_sizes, float)
    if (
        bounds.shape != (n, 2)
        or lot.shape != (n,)
        or not np.isfinite(bounds).all()
        or not np.isfinite(lot).all()
        or min(lot) <= 0
        or np.any(bounds[:, 0] > bounds[:, 1])
        or max_evaluations < 1
    ):
        raise ValueError("Finite ordered bounds and positive lot sizes required")
    lo = np.ceil(bounds[:, 0] / lot - 1e-10).astype(int)
    hi = np.floor(bounds[:, 1] / lot + 1e-10).astype(int)
    if np.any(lo > hi):
        raise ValueError("Empty position lattice")
    size = prod(int(b - a + 1) for a, b in zip(lo, hi))
    cache = {}
    controls = dict(
        risk_aversion=risk_aversion,
        max_liquidation=max_liquidation,
        max_es=max_es,
        turnover_costs=turnover_costs,
        **kwargs,
    )

    def evaluate(z):
        z = tuple(map(int, z))
        if z not in cache:
            if len(cache) >= max_evaluations:
                return None
            _, rows = select_cross_margin(
                legs,
                wallets,
                [np.asarray(z) * lot],
                marks,
                times,
                conversion,
                funding_rates,
                funding_mask,
                **controls,
            )
            cache[z] = rows[0]
        return cache[z]

    def value(r):
        return r.objective if r is not None and r.feasible else -np.inf

    if size <= max_evaluations:
        for z in product(*(range(a, b + 1) for a, b in zip(lo, hi))):
            evaluate(z)
    else:
        # Seeds include current, zero, midpoint, both extreme corners and
        # per-coordinate extremes. Deterministic search in lattice units.
        current = np.clip(
            np.rint(np.array([l.position for l in legs]) / lot).astype(int), lo, hi
        )
        zero = np.clip(np.zeros(n, int), lo, hi)
        mid = (lo + hi) // 2
        seeds = [current, zero, mid, lo, hi]
        for j in range(n):
            for q in (lo[j], hi[j]):
                z = current.copy()
                z[j] = q
                seeds.append(z)
        for z in seeds:
            evaluate(z)
        strides = np.maximum(1, (hi - lo) // 4)
        while len(cache) < max_evaluations:
            prev = len(cache)
            ordered = sorted(cache, key=lambda z: value(cache[z]), reverse=True)
            parents = ordered[: min(4, len(ordered))]
            # Also explore coupled two-leg hedge moves, not just single positions.
            for p in parents:
                p = np.asarray(p)
                for j in range(n):
                    for sign in (-1, 1):
                        z = p.copy()
                        z[j] += sign * strides[j]
                        evaluate(np.clip(z, lo, hi))
                        for k in range(j + 1, n):
                            for other in (-1, 1):
                                y = z.copy()
                                y[k] += other * strides[k]
                                evaluate(np.clip(y, lo, hi))
                        if len(cache) >= max_evaluations:
                            break
                    if len(cache) >= max_evaluations:
                        break
                if len(cache) >= max_evaluations:
                    break
            if len(cache) == prev:
                if np.all(strides == 1):
                    break
                strides = np.maximum(1, strides // 2)
    feasible = [r for r in cache.values() if r.feasible]
    best = max(feasible, key=lambda r: r.objective) if feasible else None
    complete = len(cache) == size
    status = (
        ("FINITE_LATTICE_OPTIMUM" if best else "FINITE_LATTICE_INFEASIBLE")
        if complete
        else ("BUDGETED_NONLINEAR_SEARCH" if best else "NO_FEASIBLE_CANDIDATE_FOUND")
    )
    validation = None
    if holdout is not None and best is not None:
        # The caller supplies independent marks/rates/conversions; do not
        # select a different candidate on the held-out paths.
        h = dict(holdout)
        hm = h.pop("marks")
        ht = h.pop("times")
        hc = h.pop("conversion")
        hr = h.pop("funding_rates", None)
        hf = h.pop("funding_mask", None)
        if h:
            raise ValueError("Unknown holdout fields")
        _, rows = select_cross_margin(
            legs, wallets, [best.positions], hm, ht, hc, hr, hf, **controls
        )
        validation = rows[0]
        if not validation.feasible:
            status += "_HOLDOUT_RISK_FAILED"
    return LotOptimization(
        best, tuple(cache.values()), size, len(cache), status, validation
    )
