"""Shared contract dispatcher and batched conditional state valuation.
The default is direct real-space Laguerre, never Fourier inversion.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import roots_legendre

from ..admissibility import boundary
from ..contracts import (
    Asian,
    Barrier,
    BinaryAsian,
    Forward,
    Futures,
    InversePerpetual,
    Leg,
    LinearPerpetual,
    Lookback,
    Option,
    VarianceSwap,
)
from ..contracts.advanced import Chooser, Compound, GeometricAsian
from ..contracts.continuous import ContinuousBarrier
from ..contracts.events import BoundedClaim
from ..contracts.extended import (
    American,
    ArithmeticAsian,
    ContinuousAsian,
    ContinuousLookback,
    DiscreteLookback,
    DiscreteVariance,
    VarianceOption,
)
from ..contracts.settlement import AnchoredInversePerpetual, PeriodicFunding
from ..model import Arguments, state
from .options import OptionPricer
from .simulation import price_path


@dataclass(frozen=True)
class Stock:
    multiplier: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("Positive multiplier required")


@dataclass(frozen=True)
class ForwardStart:
    reset: float
    maturity: float
    strike_ratio: float = 1.0
    kind: str = "call"

    def __post_init__(self):
        if (
            not np.isfinite([self.reset, self.maturity, self.strike_ratio]).all()
            or not 0 <= self.reset < self.maturity
            or self.strike_ratio <= 0
            or self.kind not in ("call", "put")
        ):
            raise ValueError("Invalid forward-start option")


@dataclass(frozen=True)
class VolatilitySwap:
    maturity: float
    strike: float = 0.0
    notional: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite([self.maturity, self.strike, self.notional]).all()
            or self.maturity <= 0
            or self.strike < 0
            or self.notional <= 0
        ):
            raise ValueError("Invalid volatility swap")


class PricingEngine:
    def __init__(self, engine, **settings):
        self.engine = engine
        self.options = OptionPricer(engine, **settings)
        self.settings = settings
        self._killed = {}
        self._variance_cache = {}
        self._feedback_cache = {}

    @property
    def params(self):
        return self.engine.params

    def price(self, contract, S, v, quantity="price", **kwargs):
        P = self.params
        v = state(v)
        if not np.isfinite(S) or S <= 0:
            raise ValueError("Positive spot required")
        if isinstance(contract, Stock):
            return contract.multiplier * S
        if not boundary(P) or P.premium != 0 and v.sum() == 0:
            raise ValueError("Q measure uncertified")
        from ..contracts.funding_rule import FeedbackPerpetual

        if isinstance(contract, FeedbackPerpetual):
            f = self.feedback_solution(contract)
            return (
                f.funding_rate(v, annualized=True)
                if quantity == "funding"
                else f.mark(S, v)
            )
        if isinstance(contract, PeriodicFunding):
            return contract.fair_rate(self.engine, S, v)
        if isinstance(contract, (LinearPerpetual, AnchoredInversePerpetual)):
            if quantity == "funding":
                return contract.funding_rate(P, v)
            return contract.mark(S, v)
        if isinstance(contract, InversePerpetual):
            raise NotImplementedError(
                "Coin settlement alone does not define a fair mark"
            )
        if isinstance(contract, Forward):
            return (
                contract.fair_delivery(P, S)
                if quantity == "delivery"
                else contract.value(P, S)
            )
        if isinstance(contract, Futures):
            return contract.mark(P, S)
        if isinstance(contract, VarianceSwap):
            return (
                contract.fair_strike(self.engine, v)
                if quantity == "variance"
                else contract.value(self.engine, v)
            )
        if isinstance(contract, VolatilitySwap):
            f = self.volatility_strike(
                contract.maturity,
                v,
                kwargs.get("nodes", 24),
                kwargs.get("tail_width", 12.0),
            )
            return (
                f
                if quantity == "volatility"
                else contract.notional
                * np.exp(-P.r * contract.maturity)
                * (f - contract.strike)
            )
        from ..contracts.quanto import QuantoEuropean, QuantoPerpetual

        if isinstance(contract, QuantoEuropean):
            from .quanto import quanto_price

            return quanto_price(self, contract, S, v)
        if isinstance(contract, QuantoPerpetual):
            return (
                contract.funding_rate(P, v)
                if quantity == "funding"
                else contract.mark(S, v)
            )
        if isinstance(contract, ContinuousLookback):
            from .path_spectral import continuous_lookback

            self.last_path = continuous_lookback(
                self,
                contract,
                S,
                v,
                kwargs.get("nodes", 12),
                kwargs.get("upper_multiple", 3.0),
                kwargs.get("barrier_modes", 24),
                kwargs.get("barrier_nodes", 160),
                kwargs.get("remote_width", 2.0),
                kwargs.get("moment_order", 1.5),
            )
            return self.last_path.value
        if isinstance(contract, ContinuousAsian):
            from .path_spectral import continuous_asian

            if (
                kwargs.get(
                    "asian_method",
                    "accumulator" if "accumulator_nodes" in kwargs else "homogeneous",
                )
                == "homogeneous"
            ):
                from .homogeneous_asian import homogeneous_continuous_asian

                self.last_path = homogeneous_continuous_asian(
                    self,
                    contract,
                    S,
                    v,
                    kwargs.get("fixings", 16),
                    kwargs.get("event_nodes", 24),
                )
            elif (
                kwargs.get(
                    "asian_method",
                    "accumulator" if "accumulator_nodes" in kwargs else "homogeneous",
                )
                == "accumulator"
            ):
                self.last_path = continuous_asian(
                    self,
                    contract,
                    S,
                    v,
                    kwargs.get("fixings", 16),
                    kwargs.get("accumulator_nodes", 32),
                    kwargs.get("event_nodes", 24),
                )
            else:
                raise ValueError("Unknown Asian method")
            return self.last_path.value
        if isinstance(contract, VarianceOption):
            from .path_spectral import continuous_variance

            self.last_path = continuous_variance(
                self,
                contract,
                S,
                v,
                kwargs.get("accumulator_nodes", 64),
                kwargs.get("jump_nodes", 48),
                kwargs.get("variance_jump_method", "analytic"),
            )
            return self.last_path.value
        if isinstance(contract, American):
            if kwargs.get("american_method") == "lifted":
                from .lifted_obstacle import solve_lifted_american

                self.last_american = solve_lifted_american(
                    self,
                    contract,
                    S,
                    v,
                    steps=kwargs.get("exercise_steps", 24),
                    collocation_points=kwargs.get("collocation_points", 17),
                    tolerance=kwargs.get("obstacle_tolerance", 1e-4),
                    max_dim=kwargs.get("max_dim", 900),
                    max_rows=kwargs.get("max_rows", 30000),
                    exchange_batch=kwargs.get("exchange_batch", 24),
                    max_exchange=kwargs.get("max_exchange", 6),
                    rho=kwargs.get("vi_rho", 1.0),
                    maxiter=kwargs.get("vi_maxiter", 3000),
                )
                return self.last_american.value
            if kwargs.get("american_method", "penalty") == "implicit":
                from .implicit_obstacle import solve_implicit_obstacle

                self.last_american = solve_implicit_obstacle(
                    self,
                    contract,
                    S,
                    v,
                    steps=kwargs.get("exercise_steps", 24),
                    collocation_points=kwargs.get("collocation_points", 31),
                    tolerance=kwargs.get("obstacle_tolerance", 1e-5),
                    max_dim=kwargs.get("max_dim", 900),
                    max_eval_entries=kwargs.get("max_eval_entries", 5_000_000),
                    rho=kwargs.get("vi_rho", 1.0),
                    maxiter=kwargs.get("vi_maxiter", 3000),
                    refine=kwargs.get("refine_time", False),
                )
                return self.last_american.value
            if kwargs.get("american_method", "penalty") == "obstacle":
                from .obstacle import solve_obstacle

                self.last_american = solve_obstacle(
                    self,
                    contract,
                    S,
                    v,
                    steps=kwargs.get("exercise_steps", 24),
                    collocation_points=kwargs.get("collocation_points", 61),
                    tolerance=kwargs.get("obstacle_tolerance", 1e-7),
                    max_dim=kwargs.get("max_dim", 900),
                    max_eval_entries=kwargs.get("max_eval_entries", 5_000_000),
                    refine=kwargs.get("refine_time", False),
                )
                return self.last_american.value
            if kwargs.get("american_method", "penalty") != "penalty":
                raise ValueError("Unknown American method")
            from .american import refine_american

            self.last_american = refine_american(
                self,
                contract,
                S,
                v,
                penalty=kwargs.get("penalty", 300.0),
                max_dim=kwargs.get("max_dim", 1200),
                max_eval_entries=kwargs.get("max_eval_entries", 20_000_000),
            )
            return self.last_american.value
        if isinstance(contract, (ArithmeticAsian, DiscreteLookback, DiscreteVariance)):
            from .path_spectral import (
                arithmetic_asian,
                discrete_lookback,
                discrete_variance,
            )

            if isinstance(contract, ArithmeticAsian):
                if (
                    kwargs.get(
                        "asian_method",
                        "accumulator"
                        if "accumulator_nodes" in kwargs
                        else "homogeneous",
                    )
                    == "homogeneous"
                ):
                    from .homogeneous_asian import homogeneous_asian

                    self.last_path = homogeneous_asian(
                        self, contract, S, v, kwargs.get("event_nodes", 24)
                    )
                elif (
                    kwargs.get(
                        "asian_method",
                        "accumulator"
                        if "accumulator_nodes" in kwargs
                        else "homogeneous",
                    )
                    == "accumulator"
                ):
                    self.last_path = arithmetic_asian(
                        self,
                        contract,
                        S,
                        v,
                        kwargs.get("accumulator_nodes", 24),
                        kwargs.get("event_nodes", 24),
                    )
                else:
                    raise ValueError("Unknown Asian method")
            elif isinstance(contract, DiscreteLookback):
                self.last_path = discrete_lookback(
                    self,
                    contract,
                    S,
                    v,
                    kwargs.get("nodes", 16),
                    kwargs.get("upper_multiple", 3.0),
                )
            else:
                self.last_path = discrete_variance(
                    self,
                    contract,
                    S,
                    v,
                    kwargs.get("accumulator_nodes", 32),
                    kwargs.get("return_nodes", 100),
                    kwargs.get("return_extent", 1.5),
                )
            return self.last_path.value
        if isinstance(contract, BoundedClaim):
            from .events import price_claim

            return price_claim(self, contract, S, v)
        if isinstance(contract, ContinuousBarrier):
            from .continuous import ContinuousBarrierPricer

            key = (
                kwargs.get("barrier_modes", 24),
                kwargs.get("barrier_nodes", 160),
                kwargs.get("remote_width", 2.0),
            )
            if key not in self._killed:
                self._killed[key] = ContinuousBarrierPricer(self.options, *key)
            return self._killed[key].price(contract, S, v).value
        if isinstance(contract, (Chooser, Compound, GeometricAsian)):
            from .advanced import chooser, compound, geometric_asian

            return {
                Chooser: chooser,
                Compound: compound,
                GeometricAsian: geometric_asian,
            }[type(contract)](self, contract, S, v)
        if isinstance(contract, ForwardStart):
            return self.forward_start(contract, S, v)
        if isinstance(contract, (Asian, BinaryAsian, Lookback)):
            if not kwargs.get("allow_simulation", False):
                raise ValueError(
                    "Path payoff requires explicit allow_simulation=True; sampling/time discretization error"
                )
            return price_path(
                P,
                contract,
                S,
                v,
                kwargs.get("paths", 4096),
                kwargs.get("steps", 128),
                kwargs.get("seed", 0),
            ).value
        if isinstance(contract, (list, tuple)) and all(
            isinstance(l, Leg) for l in contract
        ):
            return sum(
                l.quantity * self.price(l.contract, S, v, **kwargs) for l in contract
            )
        if quantity != "price":
            raise ValueError("Unsupported quote quantity")
        return self.options.price(contract, S, v)

    def price_checked(self, contract, S, v, **controls):
        from ..numerics.acceptance import checked_price

        return checked_price(self, contract, S, v, **controls)

    def forward_start(self, c, S, v):
        # At reset, value is S_reset times a variance-state function. Use the
        # share measure for the first interval; no strike or spot quadrature.
        E = self.engine
        P = self.params
        o = Option(c.strike_ratio, c.maturity - c.reset, c.kind)
        if self.options._parity(o):
            # Match OptionPricer: at reset the call is the put plus
            # S_reset (e^{-q tau} - k e^{-r tau}), and E^Q[e^{-r reset} S_reset]
            # = S e^{-q reset}.
            tau = o.maturity
            return self.forward_start(replace(c, kind="put"), S, v) + S * np.exp(
                -P.q * c.reset
            ) * (np.exp(-P.q * tau) - c.strike_ratio * np.exp(-P.r * tau))
        stock, fun, left, right = self.options._payoff(o)
        solver = self.options.solver(stock)
        x = -np.log(c.strike_ratio)
        st = solver.propagate(solver.terminal(fun, left, right), o.maturity)
        H = np.einsum("ijk,k->ij", st.coefficients, solver.log.values(x))
        H[0, 0] += solver.anchor(x, st.left, st.right)
        if not stock:
            H *= c.strike_ratio
        A = Arguments(z=1, omega=1)
        G = E.operators(A)[1][0]
        E._check(A, c.reset, v)
        l1, l2 = E.evaluation(v)
        # E^Q[e^{X_reset-X_0} f(V_reset)] with discount to today.
        return float(
            S * np.exp(-P.r * c.reset) * (l1 @ G.propagate(H, c.reset) @ l2).real
        )

    def volatility_strike(self, t, v, nodes=24, tail_width=12.0):
        # sqrt identity with finite upper y limit and analytic leading tail.
        # Remaining tail is bounded by L(s_max) sqrt(scale)/(sqrt(pi*t)*tail_width)
        # if the Laplace values are exact; finite spectral errors remain separate.
        from scipy.linalg import expm

        E = self.engine
        P = self.params
        scale = max(
            t * float(np.sum(v)),
            t * float(P.arr("beta") @ (1 / P.arr("kappa_q"))),
            1e-8,
        )
        if t <= 0 or nodes < 4 or tail_width <= 0:
            raise ValueError("Invalid volatility quadrature")
        x, w = roots_legendre(nodes)
        y = (x + 1) * tail_width / 2
        w = w * tail_width / 2
        s = y * y / scale
        l1, l2 = E.evaluation(v)
        X = E.initial((0, 0))
        vals = []

        def laplace(j):
            A = Arguments(omega=1, gamma=(-j, -j, -2 * P.a * j), xi=-j)
            E._check(A, t, v)
            G = E.operators(A)[1][0]
            Y = (
                (expm(t * G.dense()) @ X.ravel(order="F")).reshape(G.shape, order="F")
                if E.n**2 <= 256
                else G.propagate(X, t)
            )
            val = float((l1 @ Y @ l2).real)
            if not -1e-6 <= val <= 1 + 1e-6:
                raise ValueError(
                    "Laplace transform violates probability bounds; refine solver"
                )
            return val

        for j in s:
            vals.append(1 - laplace(j))
        pref = np.sqrt(scale) / np.sqrt(np.pi * t)
        tail = laplace(tail_width**2 / scale)
        self.last_volatility_tail_indicator = pref * abs(tail) / tail_width
        return float(pref * (np.dot(w, np.asarray(vals) / y**2) + 1 / tail_width))

    def variance_strikes(self, t, V):
        E = self.engine
        P = self.params
        V = np.asarray(V, float)
        kap = P.arr("kappa_q")
        th = P.arr("beta") / kap
        integ = th * t + (V - th) * (-np.expm1(-kap * t)) / kap
        if P.a:
            if t not in self._variance_cache:
                from ..differentiation.arguments import derivative_operator
                from ..differentiation.matched import tangent_action

                A = Arguments(omega=1)
                G = E.operators(A)[1][0]
                D = derivative_operator(E, A, "gamma_cross")
                X = E.initial((0, 0)).ravel(order="F")
                _, Y = tangent_action(G.linear(), D.linear(), X, np.zeros_like(X), t)
                self._variance_cache[t] = Y.reshape(G.shape, order="F").real
            a, b = [base.values(V[:, i]) for i, base in enumerate(E.bases)]
            cross = np.einsum(
                "im,ij,jm->m", a, self._variance_cache[t], b, optimize=True
            )
        else:
            cross = 0.0
        return (integ.sum(1) + 2 * P.a * cross) / t + P.lambda_q * (
            P.sigma_j**2 + P.mu_j_q**2
        )

    def batch(self, contract, S, V, quantity="price", **kwargs):
        V = np.asarray(V, float)
        S = np.broadcast_to(S, (len(V),))
        P = self.params
        E = self.engine
        if (
            V.ndim != 2
            or V.shape[1] != 2
            or not np.isfinite(V).all()
            or np.any(V < 0)
            or np.any(S <= 0)
            or not np.isfinite(S).all()
        ):
            raise ValueError("Invalid states")
        if len(V) == 0:
            return np.empty(0)
        if not isinstance(contract, Stock) and (
            not boundary(P) or P.premium != 0 and np.any(V.sum(1) == 0)
        ):
            raise ValueError("Uncertified Q measure")
        if isinstance(contract, Stock):
            return contract.multiplier * S
        if isinstance(contract, (LinearPerpetual, AnchoredInversePerpetual)):
            if quantity == "funding":
                f = contract.funding_coefficients(P)
                return f[0] + V @ f[1:3] + f[3] * np.sqrt(V.prod(1))
            return S * np.exp(contract.basis[0] + V @ np.array(contract.basis[1:]))
        if isinstance(contract, PeriodicFunding):
            c = contract.contract
            z0, *z = c.basis
            F = S * np.exp(z0 + V @ z)
            T = contract.interval
            if isinstance(c, LinearPerpetual):
                base = F
                E1 = (
                    S
                    * np.exp(z0)
                    * E.conditional_values(
                        Arguments(z=1, p=tuple(z), omega=1), T, V
                    ).real
                )
                gain = E1 - base
            else:
                base = 1 / F
                E1 = E.conditional_values(
                    Arguments(p=tuple(-a for a in z), omega=1), T, V
                ).real / (S * np.exp(z0 + (P.r - P.q) * T))
                gain = base - E1
            den = T * (E1 if contract.notional_at == "end" else base)
            if np.any(den <= 0):
                raise ValueError("Invalid expected notional")
            return gain / den
        if isinstance(contract, VarianceSwap):
            f = self.variance_strikes(contract.maturity, V)
            return (
                f
                if quantity == "variance"
                else contract.notional
                * np.exp(-P.r * contract.maturity)
                * (f - contract.strike)
            )
        if (
            isinstance(contract, Option)
            and not contract.exercise
            and not self.options._compressors
        ):
            o = contract
            if self.options._parity(o):
                # Match OptionPricer.price: call = cash put + parity offset.
                put = self.batch(replace(o, kind="put"), S, V, quantity, **kwargs)
                return put + self.options.parity_offset(o, S)
            stock, fun, _left, _right = self.options._payoff(o)
            solver = self.options.solver(stock)
            x = np.log(S / o.strike)
            scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
            if o.maturity == 0:
                return scale * fun(x)
            self.options.price(o, S[0], V[0])
            key = (o.kind, o.payoff, o.maturity, (), (), None, None, stock)
            H = self.options._cache[key]
            a, b = [base.values(V[:, i]) for i, base in enumerate(E.bases)]
            if np.all(x == x[0]):
                Hx = H.coefficients @ solver.log.values(x[0])
                values = (a * (Hx @ b)).sum(axis=0)
            else:
                L = np.column_stack([solver.log.values(z) for z in x])
                values = np.einsum(
                    "im,jm,km,ijk->m", a, b, L, H.coefficients, optimize=True
                )
            return scale * (solver.anchor(x, H.left, H.right) + values)
        return np.array(
            [self.price(contract, s, v, quantity, **kwargs) for s, v in zip(S, V)]
        )

    def feedback_solution(self, contract):
        from ..contracts.funding_rule import FeedbackPerpetual
        from ..pricing.perpetual_rule import solve_funding_rule

        if not isinstance(contract, FeedbackPerpetual):
            raise TypeError("FeedbackPerpetual required")
        if contract not in self._feedback_cache:
            r = solve_funding_rule(
                self.engine,
                contract.rule,
                contract.counts,
                max_iterations=contract.max_iterations,
                tolerance=contract.tolerance,
                repair_tolerance=contract.repair_tolerance,
            )
            if (
                contract.require_stable
                and r.status != "FINITE_FIXED_POINT_ANCHOR_STABLE"
            ):
                raise ValueError(
                    "Feedback perpetual terminal-anchor stability unverified"
                )
            self._feedback_cache[contract] = r
        return self._feedback_cache[contract]

    def train_reduction(self, contracts, ranks, **kwargs):
        self.options.train_reduction(contracts, ranks, **kwargs)
        return self

    def structural_sensitivity(self, contract, S, v, direction, **kwargs):
        from ..contracts.funding_rule import FeedbackPerpetual

        if isinstance(contract, FeedbackPerpetual):
            from ..differentiation.funding_jets import feedback_structural_second
            from ..differentiation.matched import Sensitivity

            r = feedback_structural_second(
                self, contract, S, v, direction, np.zeros(19), **kwargs
            )
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        if isinstance(contract, DiscreteVariance):
            from ..differentiation.discrete_variance import discrete_variance_second
            from ..differentiation.matched import Sensitivity

            r = discrete_variance_second(
                self, contract, S, v, direction, np.zeros(19), **kwargs
            )
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        if (
            isinstance(contract, (DiscreteLookback, ContinuousLookback))
            or isinstance(contract, Barrier)
            and not contract.option.exercise
        ):
            from ..differentiation.linear_events import linear_event_second
            from ..differentiation.matched import Sensitivity

            r = linear_event_second(
                self, contract, S, v, direction, np.zeros(19), **kwargs
            )
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        if isinstance(contract, VarianceOption):
            from ..differentiation.matched import Sensitivity
            from ..differentiation.variance_option import variance_option_second

            r = variance_option_second(
                self, contract, S, v, direction, np.zeros(19), **kwargs
            )
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        if isinstance(contract, (ArithmeticAsian, ContinuousAsian)):
            from ..differentiation.matched import Sensitivity
            from ..differentiation.path_jets import asian_second

            r = asian_second(self, contract, S, v, direction, np.zeros(19), **kwargs)
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        if isinstance(contract, ContinuousBarrier):
            from ..differentiation.killed import continuous_barrier_second
            from ..differentiation.matched import Sensitivity

            r = continuous_barrier_second(
                self, contract, S, v, direction, np.zeros(19), **kwargs
            )
            return Sensitivity(r.value, r.first_x, r.method, r.notes)
        from ..differentiation.realspace import direct_sensitivity

        return direct_sensitivity(self.options, contract, S, v, direction)

    def structural_second(
        self, contract, S, v, direction_x, direction_y=None, **kwargs
    ):
        from ..contracts.funding_rule import FeedbackPerpetual

        if isinstance(contract, FeedbackPerpetual):
            from ..differentiation.funding_jets import feedback_structural_second

            return feedback_structural_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        if isinstance(contract, DiscreteVariance):
            from ..differentiation.discrete_variance import discrete_variance_second

            return discrete_variance_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        if (
            isinstance(contract, (DiscreteLookback, ContinuousLookback))
            or isinstance(contract, Barrier)
            and not contract.option.exercise
        ):
            from ..differentiation.linear_events import linear_event_second

            return linear_event_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        if isinstance(contract, VarianceOption):
            from ..differentiation.variance_option import variance_option_second

            return variance_option_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        if isinstance(contract, (ArithmeticAsian, ContinuousAsian)):
            from ..differentiation.path_jets import asian_second

            return asian_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        if isinstance(contract, ContinuousBarrier):
            from ..differentiation.killed import continuous_barrier_second

            return continuous_barrier_second(
                self, contract, S, v, direction_x, direction_y, **kwargs
            )
        from ..differentiation.direct_second import direct_second

        return direct_second(self.options, contract, S, v, direction_x, direction_y)

    def structural_hessian(self, contract, S, v, indices=None, **kwargs):
        from ..differentiation.structural import NAMES

        ids = tuple(
            (i for i in range(19) if not self.params.restricted_mode or i != 17)
            if indices is None
            else indices
        )
        D = np.eye(19)[list(ids)]
        H = np.zeros((len(ids), len(ids)))
        g = np.zeros(len(ids))
        value = None
        for i, d in enumerate(D):
            for j, e in enumerate(D[: i + 1]):
                out = self.structural_second(contract, S, v, d, e, **kwargs)
                H[i, j] = H[j, i] = out.mixed
                g[i] = out.first_x
                value = out.value
        return {
            "value": value,
            "gradient": g,
            "hessian": H,
            "names": tuple(NAMES[i] for i in ids),
            "method": "direct",
        }

    def greeks(self, contract, S, v, method="auto", **kwargs):
        if method not in ("auto", "analytic", "difference"):
            raise ValueError("Unknown Greek method")
        if (
            method == "analytic"
            or method == "auto"
            and isinstance(contract, Option)
            and not contract.exercise
            and contract.maturity > 0
            and not self.options._compressors
        ):
            from .analytic_greeks import direct_greeks

            return direct_greeks(self, contract, S, v, kwargs.get("side", "right"))
        from .greeks import local_greeks

        out = local_greeks(self, contract, S, v, **kwargs)
        out["status"] = "FINITE_DIFFERENCE_STATE_GREEKS"
        return out
