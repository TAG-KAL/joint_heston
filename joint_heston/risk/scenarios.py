"""Portfolio P/Q holding-period gains, using common simulated states and cached Q marks.
No revaluation of unsupported path-dependent states is silently substituted.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from ..contracts import (
    BinaryAsian,
    Forward,
    Futures,
    LinearPerpetual,
    Option,
    VarianceSwap,
)
from ..contracts.settlement import AnchoredInversePerpetual
from ..core import simulate_states
from ..pricing.unified import Stock
from .portfolio import gain_statistics


@dataclass(frozen=True)
class Holding:
    contract: object
    position: float = 0.0
    name: str = ""
    transaction_cost: float = 0.0  # cash per unit turnover
    margin: float = 0.0  # cash per absolute unit; explicit user input

    def __post_init__(self):
        if (
            not np.isfinite([self.position, self.transaction_cost, self.margin]).all()
            or min(self.transaction_cost, self.margin) < 0
        ):
            raise ValueError("Invalid holding")


@dataclass(frozen=True)
class GainScenarios:
    gains: np.ndarray
    marks: np.ndarray
    funded_capital: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    horizon: float
    measure: str
    paths: object
    notes: str = "Full-truncation Euler scenarios and finite spectral future marks; funding uses left-endpoint quadrature, sampling/time bias not certified."


@dataclass(frozen=True)
class PortfolioSolution:
    positions: np.ndarray
    turnover: np.ndarray
    expected_gain: float
    variance: float
    transaction_cost: float
    margin_used: float
    objective: float
    success: bool
    message: str


class Portfolio:
    def __init__(self, holdings):
        self.holdings = tuple(holdings)
        if not self.holdings or any(not isinstance(h, Holding) for h in self.holdings):
            raise ValueError("Holdings required")

    @property
    def positions(self):
        return np.array([h.position for h in self.holdings])

    def scenarios(
        self,
        pricer,
        S,
        v,
        horizon,
        paths=1024,
        steps=32,
        measure="P",
        seed=0,
        finance=True,
    ):
        """Simulate gains on a common grid, settling binary Asians at expiry."""
        P = pricer.params
        binary = None
        for h in self.holdings:
            c = h.contract
            if not isinstance(
                c,
                (
                    Stock,
                    Option,
                    BinaryAsian,
                    Forward,
                    Futures,
                    LinearPerpetual,
                    AnchoredInversePerpetual,
                    VarianceSwap,
                ),
            ):
                raise NotImplementedError(
                    "Holding-period state/payoff tracking not implemented for "
                    + type(c).__name__
                )
            if isinstance(c, BinaryAsian):
                if horizon != c.maturity:
                    raise ValueError(
                        "Binary Asian scenarios require a holding horizon equal to expiry"
                    )
                binary = c
            if isinstance(c, Option) and c.exercise:
                raise NotImplementedError(
                    "Early exercise decisions inside holding horizon not implemented"
                )
            if hasattr(c, "maturity") and horizon > c.maturity:
                raise ValueError("Horizon cannot exceed contract maturity")
        # All BinaryAsian contracts share the same final-minute fixing schedule.
        times = None if binary is None else binary.simulation_times(steps)
        rng = np.random.default_rng(seed)
        sc = simulate_states(P, S, v, horizon, paths, steps, measure, rng, times=times)
        if binary is not None:
            # Use separate Q paths for the initial mark and common Q draws across
            # strikes. Drawing the mark seed here preserves the seeded P path sample.
            mark_seed = np.random.SeedSequence(
                rng.integers(2**32, size=4), spawn_key=(1,)
            )
        V = sc.variance[:, -1]
        ST = sc.spot[:, -1]
        dt = np.diff(sc.times)
        fundfactor = np.exp(P.r * (horizon - sc.times[1:]))
        g = []
        marks = []
        capital = []
        for h in self.holdings:
            c = h.contract
            if isinstance(c, BinaryAsian):
                mark = pricer.price(
                    c,
                    S,
                    v,
                    allow_simulation=True,
                    paths=paths,
                    steps=steps,
                    seed=mark_seed,
                )
            else:
                mark = pricer.price(c, S, v)
            marks.append(mark)
            is_settled = isinstance(
                c, (Futures, LinearPerpetual, AnchoredInversePerpetual)
            )
            capital.append(0.0 if is_settled else mark)
            if isinstance(c, BinaryAsian):
                terminal = c.payoff(sc.spot, sc.times)
            elif isinstance(c, Stock):
                # reinvest dividends in cash at r to holding horizon
                dividends = (
                    c.multiplier
                    * P.q
                    * np.sum(
                        sc.spot[:, :-1] * dt * (fundfactor if finance else 1.0), axis=1
                    )
                )
                terminal = c.multiplier * ST + dividends
            elif isinstance(c, LinearPerpetual):
                z0, z1, z2 = c.basis
                F = sc.spot * np.exp(
                    z0 + z1 * sc.variance[..., 0] + z2 * sc.variance[..., 1]
                )
                f = c.funding_coefficients(P)
                a, b = sc.variance[:, :-1, 0], sc.variance[:, :-1, 1]
                rate = f[0] + f[1] * a + f[2] * b + f[3] * np.sqrt(a * b)
                # Cash-settled gains including discrete reinvestment of variation margin.
                cash = np.diff(F, axis=1) - rate * F[:, :-1] * dt
                g.append(
                    c.multiplier
                    * np.sum(cash * (fundfactor if finance else 1.0), axis=1)
                )
                continue
            elif isinstance(c, AnchoredInversePerpetual):
                z0, z1, z2 = c.basis
                F = sc.spot * np.exp(
                    z0 + z1 * sc.variance[..., 0] + z2 * sc.variance[..., 1]
                )
                f = c.funding_coefficients(P)
                a, b = sc.variance[:, :-1, 0], sc.variance[:, :-1, 1]
                rate = f[0] + f[1] * a + f[2] * b + f[3] * np.sqrt(a * b)
                # Convert each coin cash flow into cash at the payment spot.
                coin = c.face * (-np.diff(1 / F, axis=1) - rate * dt / F[:, :-1])
                g.append(
                    np.sum(
                        coin * sc.spot[:, 1:] * (fundfactor if finance else 1.0), axis=1
                    )
                )
                continue
            elif isinstance(c, Futures):
                F = sc.spot * np.exp((P.r - P.q) * (c.maturity - sc.times))
                g.append(
                    np.sum(
                        np.diff(F, axis=1) * (fundfactor if finance else 1.0), axis=1
                    )
                )
                continue
            elif isinstance(c, VarianceSwap):
                acc = sc.realized_variance(P)[:, -1]
                rem = c.maturity - horizon
                # Include accrued RV and expected remaining RV, using original annualization.
                rest = (
                    0.0
                    if rem <= 1e-14
                    else rem * pricer.batch(VarianceSwap(rem), ST, V, "variance")
                )
                terminal = (
                    c.notional
                    * np.exp(-P.r * rem)
                    * ((acc + rest) / c.maturity - c.strike)
                )
            else:
                terminal = pricer.batch(
                    replace(c, maturity=max(0, c.maturity - horizon)), ST, V
                )
            g.append(terminal - mark * (np.exp(P.r * horizon) if finance else 1.0))
        G = np.column_stack(g)
        if not np.isfinite(G).all():
            raise FloatingPointError("Nonfinite simulated gains")
        return GainScenarios(
            G,
            np.array(marks),
            np.array(capital),
            G.mean(0),
            np.atleast_2d(np.cov(G, rowvar=False)),
            horizon,
            measure,
            sc,
        )

    def minimum_variance_hedge(self, scenarios, hedge_index):
        """Total units of the chosen instrument minimizing sample P&L variance.

        Other holdings keep their current positions. The covariance uses the
        scenario instrument gains, including the perpetual's funding cash flows.
        """
        if (
            isinstance(hedge_index, bool)
            or not isinstance(hedge_index, (int, np.integer))
            or not 0 <= hedge_index < len(self.holdings)
        ):
            raise ValueError("Expected a holding index for the hedge")
        other = self.positions
        covariance = np.asarray(scenarios.covariance)
        if covariance.shape != (other.size, other.size):
            raise ValueError("Scenario covariance dimensions must match holdings")
        unit_variance = covariance[hedge_index, hedge_index]
        if not np.isfinite(unit_variance) or unit_variance <= 0:
            raise ValueError("Hedge instrument requires positive finite gain variance")
        other[hedge_index] = 0
        units = -(other @ covariance[:, hedge_index]) / unit_variance
        if not np.isfinite(units):
            raise ValueError("Nonfinite hedge covariance or position")
        return float(units)

    def evaluate_risk(self, scenarios, confidence=0.95):
        return gain_statistics(scenarios.gains, self.positions, confidence)

    def optimize(
        self,
        scenarios,
        risk_aversion=1.0,
        bounds=None,
        margin_budget=None,
        gross_limit=None,
        net_target=None,
        capital_budget=None,
        exposure_matrix=None,
        exposure_target=None,
    ):
        """Mean-variance of monetary horizon gains, less turnover cost.
        Introduce auxiliary absolute position/turnover variables to keep constraints
        linear; capital_budget bounds absolute funded capital (no short-sale credit).
        """
        n = len(self.holdings)
        p0 = self.positions
        C = scenarios.covariance
        m = scenarios.mean
        tc = np.array([h.transaction_cost for h in self.holdings])
        margin = np.array([h.margin for h in self.holdings])
        capital = np.abs(scenarios.funded_capital)
        if risk_aversion < 0 or any(
            x is not None and (x < 0 or not np.isfinite(x))
            for x in (margin_budget, gross_limit, capital_budget)
        ):
            raise ValueError("Invalid constraints")
        if (
            bounds is None
            and gross_limit is None
            and margin_budget is None
            and capital_budget is None
        ):
            raise ValueError("Explicit position bounds or budget required")
        if bounds is not None and len(bounds) != n:
            raise ValueError("One position bound per holding")

        def unpack(x):
            return x[:n], x[n : 2 * n], x[2 * n :]

        def loss(x):
            p, u, _a = unpack(x)
            return float(-m @ p + 0.5 * risk_aversion * p @ C @ p + tc @ u)

        def jac(x):
            p, _u, _a = unpack(x)
            return np.r_[-m + risk_aversion * C @ p, tc, np.zeros(n)]

        cons = [
            {
                "type": "ineq",
                "fun": lambda x: np.r_[
                    unpack(x)[1] - (unpack(x)[0] - p0),
                    unpack(x)[1] + unpack(x)[0] - p0,
                    unpack(x)[2] - unpack(x)[0],
                    unpack(x)[2] + unpack(x)[0],
                ],
            }
        ]
        if gross_limit is not None:
            cons.append(
                {"type": "ineq", "fun": lambda x: gross_limit - unpack(x)[2].sum()}
            )
        if margin_budget is not None:
            cons.append(
                {"type": "ineq", "fun": lambda x: margin_budget - margin @ unpack(x)[2]}
            )
        if capital_budget is not None:
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda x: capital_budget - capital @ unpack(x)[2],
                }
            )
        if net_target is not None:
            cons.append(
                {"type": "eq", "fun": lambda x: unpack(x)[0].sum() - net_target}
            )
        if exposure_matrix is not None:
            A = np.atleast_2d(np.asarray(exposure_matrix, float))
            target = (
                np.zeros(A.shape[0])
                if exposure_target is None
                else np.asarray(exposure_target, float)
            )
            if A.shape[1] != n or target.shape != (A.shape[0],):
                raise ValueError("Exposure dimensions do not match holdings")
            cons.append({"type": "eq", "fun": lambda x: A @ unpack(x)[0] - target})
        sol = minimize(
            loss,
            np.r_[p0, np.zeros(n), np.abs(p0)],
            jac=jac,
            method="SLSQP",
            bounds=list(bounds or [(None, None)] * n) + [(0, None)] * (2 * n),
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 300},
        )
        p = sol.x[:n]
        turn = np.abs(p - p0)
        cost = tc @ turn
        mean = m @ p - cost
        var = p @ C @ p
        return PortfolioSolution(
            p,
            turn,
            float(mean),
            float(var),
            float(cost),
            float(margin @ np.abs(p)),
            float(mean - 0.5 * risk_aversion * var),
            bool(sol.success),
            str(sol.message),
        )

    def optimize_cvar(
        self,
        scenarios,
        confidence=0.95,
        risk_aversion=1.0,
        bounds=None,
        gross_limit=None,
        margin_budget=None,
        capital_budget=None,
    ):
        """Empirical mean-CVaR optimization by linear programming with turnover,
        gross position, margin and funded capital constraints. Loss includes cost.
        """
        from scipy.optimize import linprog

        G = scenarios.gains
        M, n = G.shape
        p0 = self.positions
        tc = np.array([h.transaction_cost for h in self.holdings])
        margin = np.array([h.margin for h in self.holdings])
        cap = np.abs(scenarios.funded_capital)
        if (
            not 0 < confidence < 1
            or risk_aversion <= 0
            or (
                bounds is None
                and gross_limit is None
                and margin_budget is None
                and capital_budget is None
            )
        ):
            raise ValueError("Invalid CVaR controls or missing exposure bounds")
        # x = [p, turnover, abs(p), threshold, positive tail slacks]
        N = 3 * n + 1 + M
        obj = np.r_[
            -G.mean(0),
            tc,
            np.zeros(n),
            risk_aversion,
            np.full(M, risk_aversion / (M * (1 - confidence))),
        ]
        A = []
        b = []
        for i in range(n):
            for sign in (-1.0, 1.0):
                row = np.zeros(N)
                row[i] = sign
                row[n + i] = -1.0
                A.append(row)
                b.append(sign * p0[i])
                row = np.zeros(N)
                row[i] = sign
                row[2 * n + i] = -1.0
                A.append(row)
                b.append(0.0)
        for weights, limit in (
            (np.ones(n), gross_limit),
            (margin, margin_budget),
            (cap, capital_budget),
        ):
            if limit is not None:
                if limit < 0 or not np.isfinite(limit):
                    raise ValueError("Invalid budget")
                row = np.zeros(N)
                row[2 * n : 3 * n] = weights
                A.append(row)
                b.append(limit)
        for i in range(M):
            row = np.zeros(N)
            row[:n] = -G[i]
            row[n : 2 * n] = tc
            row[3 * n] = -1.0
            row[3 * n + 1 + i] = -1.0
            A.append(row)
            b.append(0.0)
        sol = linprog(
            obj,
            A_ub=np.asarray(A),
            b_ub=np.array(b),
            bounds=list(bounds or [(None, None)] * n)
            + [(0, None)] * (2 * n)
            + [(None, None)]
            + [(0, None)] * M,
            method="highs",
        )
        if not sol.success:
            return {"success": False, "message": sol.message, "positions": None}
        p = sol.x[:n]
        cost = float(tc @ abs(p - p0))
        gain = G @ p - cost
        t = sol.x[3 * n]
        cvar = t + np.maximum(-gain - t, 0).mean() / (1 - confidence)
        return {
            "success": True,
            "message": sol.message,
            "positions": p,
            "expected_gain": float(gain.mean()),
            "cvar": float(cvar),
            "transaction_cost": cost,
            "margin_used": float(margin @ abs(p)),
            "objective": float(-sol.fun),
        }
