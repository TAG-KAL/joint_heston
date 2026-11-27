"""Strict opt-in empirical acceptance layer. No continuum proof implied."""

import numpy as np

from ..contracts import Barrier, Option
from ..contracts.continuous import ContinuousBarrier
from ..contracts.extended import (
    American,
    ArithmeticAsian,
    ContinuousAsian,
    DiscreteVariance,
    VarianceOption,
)


class NumericalAccuracyError(RuntimeError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def payoff_bounds(c, P, S):
    """Necessary bounds using exact first-stock-moment and payoff inequalities.
    Unknown bounds are infinite. Never invent a convergence/error certificate.
    """
    if isinstance(c, (American, Option)):
        T = c.maturity
        K = c.strike
        df = np.exp(-P.r * T)
        sf = S * np.exp(-P.q * T)
        early = isinstance(c, American) or bool(c.exercise)
        payoff = "vanilla" if isinstance(c, American) else c.payoff
        if payoff == "cash_digital":
            return 0.0, c.cash * df
        if payoff == "asset_digital":
            return 0.0, sf
        if early:
            lower = (
                max(0.0, S - K if c.kind == "call" else K - S)
                if isinstance(c, American) or 0 in c.exercise
                else 0.0
            )
            return lower, (
                S * np.exp(max(-P.q, 0) * T)
                if c.kind == "call"
                else K * np.exp(max(-P.r, 0) * T)
            )
        return (
            (max(0.0, sf - K * df), sf)
            if c.kind == "call"
            else (max(0.0, K * df - sf), K * df)
        )
    if isinstance(c, (Barrier, ContinuousBarrier)):
        _, hi = payoff_bounds(c.option, P, S)
        return 0.0, hi + getattr(c, "rebate", 0.0) * np.exp(-P.r * c.option.maturity)
    if isinstance(c, ArithmeticAsian):
        df = np.exp(-P.r * c.maturity)
        m = c.accrued + S * sum(
            w * np.exp((P.r - P.q) * t) for w, t in zip(c.weights, c.monitoring)
        )
        return (
            (df * max(m - c.strike, 0.0), df * m)
            if c.kind == "call"
            else (df * max(c.strike - m, 0.0), df * c.strike)
        )
    if isinstance(c, ContinuousAsian):
        d = P.r - P.q
        t0 = c.average_start
        t1 = c.maturity
        mean = c.accrued + S * c.remaining_weight * np.exp(d * t0) * (
            np.expm1(d * (t1 - t0)) / (d * (t1 - t0)) if d else 1.0
        )
        df = np.exp(-P.r * t1)
        return (
            (df * max(mean - c.strike, 0.0), df * mean)
            if c.kind == "call"
            else (df * max(c.strike - mean, 0.0), df * c.strike)
        )
    if isinstance(c, (VarianceOption, DiscreteVariance)) and c.kind != "swap":
        return 0.0, (
            c.strike * c.notional * np.exp(-P.r * c.maturity)
            if c.kind == "put"
            else np.inf
        )
    return -np.inf, np.inf


def checked_price(
    pricer, contract, S, v, atol=1e-3, rtol=1e-3, levels=3, controls=None, strict=True
):
    from .contract_refinement import refine_contract

    R = refine_contract(pricer, contract, S, v, atol, rtol, levels, controls)
    if strict and R.status != "REFINEMENT_TOLERANCE_MET":
        raise NumericalAccuracyError(
            "Price did not meet empirical refinement and payoff-bound requirements", R
        )
    return R
