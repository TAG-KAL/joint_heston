"""Joint quote/return objective. Quote residuals are conditional on supplied states.
Optional historical likelihood uses the positive particle filter. Not a full
joint latent-state likelihood unless quote likelihoods are included in filtering.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..constraints import Coordinates, diagnostics
from ..contracts import Forward, LinearPerpetual, VarianceSwap
from ..engine import Engine
from ..instruments import variance_swap
from ..observations import DirectReturnFilter, ParticleFilter, gaussian_quote_likelihood
from ..pricing import OptionPricer


@dataclass(frozen=True)
class Quote:
    contract: object
    S: float
    v: tuple
    value: float
    error_scale: float = 1.0
    quantity: str = "price"  # price, funding, variance
    instrument_id: str | None = None

    def __post_init__(self):
        if (
            not np.isfinite([self.S, self.value, self.error_scale]).all()
            or self.S <= 0
            or self.error_scale <= 0
        ):
            raise ValueError("Invalid quote")


class JointObjective:
    def __init__(
        self,
        quotes=(),
        returns=None,
        durations=None,
        v0=None,
        n=6,
        pricing_settings=None,
        particles=512,
        substeps=8,
        seed=0,
        return_weight=1.0,
        filter_method="particle",
        filter_settings=None,
        concurrent_quotes=None,
    ):
        self.quotes = tuple(quotes)
        self.returns = returns
        self.dt = durations
        self.v0 = v0
        self.n = n
        self.settings = pricing_settings or {
            "log_modes": 12,
            "quad_nodes": 64,
            "jump_nodes": 32,
        }
        self.particles = particles
        self.substeps = substeps
        self.seed = seed
        self.return_weight = return_weight
        self.filter_method = filter_method
        self.filter_settings = filter_settings or {}
        self.concurrent_quotes = concurrent_quotes or {}
        if filter_method not in ("particle", "laguerre"):
            raise ValueError("Unknown filter method")
        if not self.quotes and returns is None:
            raise ValueError("No observations")
        if self.concurrent_quotes and returns is None:
            raise ValueError("Concurrent quotes require return observation times")
        if not np.isfinite(return_weight) or return_weight < 0:
            raise ValueError("Invalid return likelihood weight")

    def components(self, P):
        E = Engine(P, self.n)
        pricer = OptionPricer(E, **self.settings)
        res = []
        for q in self.quotes:
            if isinstance(q.contract, VarianceSwap):
                val = (
                    q.contract.fair_strike(E, q.v)
                    if q.quantity == "variance"
                    else q.contract.value(E, q.v)
                )
            elif isinstance(q.contract, Forward):
                val = q.contract.value(P, q.S)
            elif q.quantity == "variance":
                val = variance_swap(E, float(q.contract), q.v)
            elif isinstance(q.contract, LinearPerpetual):
                val = (
                    q.contract.funding_rate(P, q.v)
                    if q.quantity == "funding"
                    else q.contract.mark(q.S, q.v)
                )
            elif q.quantity == "price":
                val = pricer.price(q.contract, q.S, q.v)
            else:
                raise ValueError("Unsupported quote quantity")
            res.append((val - q.value) / q.error_scale)
        ll = 0.0
        if self.returns is not None:
            if self.filter_method == "particle":
                callbacks = {
                    i: gaussian_quote_likelihood(pricer, qs)
                    for i, qs in self.concurrent_quotes.items()
                }
                ll = (
                    ParticleFilter(P, self.particles, self.substeps, self.seed)
                    .run(self.returns, self.dt, self.v0, callbacks)
                    .log_likelihood
                )
            else:
                l1, l2 = E.evaluation(self.v0)
                p0 = np.outer(l1, l2).ravel(order="F")
                from ..observations.smoothing import quote_operator

                updates = {
                    i: quote_operator(E, gaussian_quote_likelihood(pricer, qs))
                    for i, qs in self.concurrent_quotes.items()
                }
                if updates:
                    ll = (
                        DirectReturnFilter(E, **self.filter_settings)
                        .smooth(self.returns, self.dt, p0, updates)
                        .log_likelihood
                    )
                else:
                    ll = DirectReturnFilter(E, **self.filter_settings).run(
                        self.returns, self.dt, p0
                    )[1]
        return np.array(res), float(ll)

    def __call__(self, P):
        r, ll = self.components(P)
        return float(0.5 * r @ r - self.return_weight * ll)


def fit_joint(
    P,
    objective,
    free,
    bounds=None,
    maxiter=30,
    strict_boundary=True,
    min_eigenvalue=1e-4,
):
    chart = Coordinates(P, strict_boundary)
    x = chart.encode(P)
    ids = [chart.names.index(i) for i in free]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Distinct free coordinates required")

    def decode(y):
        z = x.copy()
        z[ids] = y
        return chart.decode(z)

    def loss(y):
        try:
            q = decode(y)
            d = diagnostics(q)
            if d["spd_min"] < min_eigenvalue or not d["boundary_certified"]:
                return 1e12
            value = objective(q)
            return value if np.isfinite(value) else 1e12
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
            return 1e12

    # Derivative-free because resampling and event projection are not smooth in general.
    sol = minimize(
        loss, x[ids], method="Powell", bounds=bounds, options={"maxiter": maxiter}
    )
    return decode(sol.x), sol
