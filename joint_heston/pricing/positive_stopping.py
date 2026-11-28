"""Independent monotone stopping benchmark, not the main Laguerre solver.

A positive one-step variance/return-bin kernel from GuardedGridFilter. For
bounded American puts and nonnegative rates, missing mass is propagated as
zero or one to give lower/upper truncation bounds for ANY completion of the
finite quadrature scheme. These do not bound time discretization, interpolation,
quadrature or the continuous diffusion. Explicitly separate time/space checks.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ..contracts.extended import American
from ..model import state
from ..observations.guarded_grid import GuardedGridFilter


@dataclass(frozen=True)
class PositiveStoppingResult:
    value: float
    lower: float
    upper: float
    european_lower: float
    european_upper: float
    intrinsic: float
    steps: int
    log_points: int
    variance_states: int
    maximum_one_step_loss: float
    status: str = "POSITIVE_FINITE_STOPPING_BRACKET"
    notes: str = "Bracket covers lost grid/quadrature probability mass in the discrete bounded-payoff scheme only; not continuous American error."


def positive_american(
    pricer,
    c,
    S,
    v,
    steps=32,
    counts=(7, 7),
    log_extent=0.8,
    log_points=161,
    shock_nodes=5,
    variance_tail=1e-5,
    jump_tail=1e-10,
    max_entries=8_000_000,
    exit_payoff=False,
):
    if (
        not isinstance(c, American)
        or c.kind != "put"
        or pricer.params.r < 0
        or steps < 1
        or log_points < 9
        or log_points % 2 != 1
        or log_extent <= 0
        or S <= 0
    ):
        raise ValueError(
            "Positive stopping benchmark supports bounded American puts, r>=0"
        )
    v = state(v)
    P = pricer.params
    K = c.strike
    x0 = np.log(S / K)
    intr = max(K - S, 0.0)
    if c.maturity == 0:
        return PositiveStoppingResult(
            intr, intr, intr, intr, intr, intr, 0, log_points, 0, 0.0, "EXACT_EXPIRY"
        )
    F = GuardedGridFilter(
        pricer.engine,
        counts=counts,
        tail=variance_tail,
        include=v,
        return_extent=log_extent,
        return_points=log_points,
        shock_nodes=shock_nodes,
        substeps=1,
        jump_tail=jump_tail,
        measure="Q",
        max_entries=max_entries,
    )
    dt = c.maturity / steps
    df = np.exp(-P.r * dt)
    raw, safe, _tail = F._step_pair(dt)
    nr = len(F.grid)
    mid = nr // 2
    # The spatial grid is centered at the requested initial moneyness.
    x = x0 + F.grid
    g = -np.expm1(np.minimum(x, 0.0))
    pay = np.broadcast_to(g, (F.n, nr)).copy()
    lo = pay.copy()
    hi = pay.copy()
    elo = pay.copy()
    ehi = pay.copy()
    # All one-step missing probability, including log-price domain exits, is
    # assigned its extremal discounted payoff; safe contains no clipped paths.
    mats = []
    mass = np.zeros_like(pay)
    for i, A in enumerate(safe):
        shift = i - mid
        l = max(0, -shift)
        h = min(nr, nr - shift)
        if l < h and np.any(A):
            B = csr_matrix(A)
            mats.append((B, l, h, shift))
            mass[:, l:h] += np.asarray(B.sum(axis=1)).ravel()[:, None]
    if np.any(mass > 1 + 1e-10) or np.any(mass < 0):
        raise FloatingPointError("Invalid positive substochastic mass")
    missing = np.maximum(1 - mass, 0.0)

    def back(Y):
        Z = np.zeros_like(Y)
        for B, l, h, shift in mats:
            Z[:, l:h] += B @ Y[:, l + shift : h + shift]
        return df * Z

    if exit_payoff:
        # The retained return bin is known even for a variance-grid exit.
        # For log-grid exits the shifted log spot is known as well. In the
        # binned discrete model exercise is feasible at the next date, so
        # immediate payoff is a rigorous lower completion on these paths.
        # At expiry it is exact for ALL retained return bins.
        known = np.zeros_like(pay)
        raw_mass = raw.sum(axis=(0, 2))
        for i, R in enumerate(raw):
            shift = i - mid
            shifted = -np.expm1(np.minimum(x + F.grid[i], 0.0))
            known += R.sum(1)[:, None] * shifted[None, :]
        safe_pay = back(pay) / df
        lost_pay = np.maximum(0.0, known - safe_pay)
        tail_loss = np.maximum(0.0, 1 - raw_mass)[:, None]
        for j in range(steps):
            if j == 0:
                lo = np.maximum(pay, back(lo) + df * lost_pay)
                hi = np.maximum(pay, back(hi) + df * (lost_pay + tail_loss))
                elo = back(elo) + df * lost_pay
                ehi = back(ehi) + df * (lost_pay + tail_loss)
            else:
                lo = np.maximum(pay, back(lo) + df * lost_pay)
                hi = np.maximum(pay, back(hi) + df * missing)
                elo = back(elo)
                ehi = back(ehi) + df * missing
    else:
        for _ in range(steps):
            lo = np.maximum(pay, back(lo))
            hi = np.maximum(pay, back(hi) + df * missing)
            elo = back(elo)
            ehi = back(ehi) + df * missing
    p = F.initial(v)
    lower = K * float(p @ lo[:, mid])
    upper = K * float(p @ hi[:, mid])
    el = K * float(p @ elo[:, mid])
    eu = K * float(p @ ehi[:, mid])
    return PositiveStoppingResult(
        (lower + upper) / 2,
        lower,
        upper,
        el,
        eu,
        intr,
        steps,
        nr,
        F.n,
        float(missing.max()),
        status="POSITIVE_FINITE_STOPPING_EXIT_PAYOFF_BRACKET"
        if exit_payoff
        else "POSITIVE_FINITE_STOPPING_BRACKET",
    )
