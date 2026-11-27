"""European, Bermudan, grid-American, digital and discretely monitored barrier prices."""

import numpy as np

from ..admissibility import boundary
from ..contracts.options import Barrier, Leg, Option
from ..model import state
from .realspace import EventSolver


class OptionPricer:
    def __init__(self, engine, **settings):
        self.engine = engine
        self.settings = settings
        self._solvers = {}
        self._cache = {}
        self._compressors = {}
        self._compressed_cache = {}
        self.last_compression = None

    def solver(self, stock):
        if stock not in self._solvers:
            self._solvers[stock] = EventSolver(
                self.engine, stock=stock, **self.settings
            )
        return self._solvers[stock]

    def train_reduction(self, contracts, ranks, tolerance=1e-4, dense_limit=1200):
        """Offline train on European payoff/source trajectories, separately by numeraire.
        Rank candidates are tested by finite error bound at pricing time, with full fallback.
        The price tolerance is absolute monetary error relative to the finite solver.
        """
        from ..numerics.certified_reduction import CertifiedTucker

        if tolerance <= 0:
            raise ValueError("Positive compression tolerance required")
        samples = {}
        for o in contracts:
            if not isinstance(o, Option) or o.exercise:
                raise ValueError("Train European contracts only")
            stock, fun, left, right = self._payoff(o)
            s = self.solver(stock)
            a = s.terminal(fun, left, right)
            xs = samples.setdefault(stock, [])
            xs.extend([a.coefficients, s.source(left, right)])
            for frac in (0.25, 0.5, 1.0):
                xs.append(s.propagate(a, o.maturity * frac).coefficients)
        for stock, xs in samples.items():
            self._compressors[stock] = (
                CertifiedTucker(self.solver(stock).generator.G, xs, ranks, dense_limit),
                tolerance,
            )
        self._compressed_cache.clear()
        return self

    def clear_reduction(self):
        self._compressors.clear()
        self._compressed_cache.clear()
        self.last_compression = None

    def _payoff(self, o):
        stock = (
            o.payoff == "asset_digital" or o.payoff == "vanilla" and o.kind == "call"
        )
        if o.payoff == "vanilla":
            if stock:
                fun = lambda x: -np.expm1(-np.maximum(x, 0.0))
                left, right = 0.0, 1.0
            else:
                fun = lambda x: -np.expm1(np.minimum(x, 0.0))
                left, right = 1.0, 0.0
        else:
            fun = (
                (lambda x: (x > 0).astype(float))
                if o.kind == "call"
                else (lambda x: (x < 0).astype(float))
            )
            left, right = (0.0, 1.0) if o.kind == "call" else (1.0, 0.0)
        return stock, fun, left, right

    def _value(self, o, S, v, barrier=None):
        stock, fun, left, right = self._payoff(o)
        solver = self.solver(stock)
        x = np.log(S / o.strike)
        T = o.maturity
        lo = (
            None
            if barrier is None or barrier.lower is None
            else np.log(barrier.lower / o.strike)
        )
        hi = (
            None
            if barrier is None or barrier.upper is None
            else np.log(barrier.upper / o.strike)
        )
        dates = () if barrier is None else barrier.monitoring
        hit = lambda x: (lo is not None and x <= lo) or (hi is not None and x >= hi)
        scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
        if 0 in dates and hit(x):
            return 0.0
        if T == 0:
            return float(scale * fun(np.asarray(x)))
        key = (o.kind, o.payoff, T, o.exercise, dates, lo, hi, stock)
        if stock in self._compressors and not o.exercise and barrier is None:
            from .realspace import BoundedState

            comp, tol = self._compressors[stock]
            l1, l2 = self.engine.evaluation(v)
            evalnorm = (
                abs(scale)
                * np.exp(-solver.generator.discount * T)
                * np.linalg.norm(l1)
                * np.linalg.norm(l2)
                * np.linalg.norm(solver.log.values(x))
            )
            threshold = tol / max(evalnorm, 1e-12)
            r = self._compressed_cache.get(key)
            if r is None or r.bound > threshold:
                a = solver.terminal(fun, left, right)
                r = comp.propagate(
                    a.coefficients, T, solver.source(left, right), threshold
                )
                self._compressed_cache[key] = r
            disc = np.exp(-solver.generator.discount * T)
            self.last_compression = r
            return scale * solver.value(
                BoundedState(disc * r.coefficients, disc * left, disc * right), x, v
            )
        if key not in self._cache:
            s = solver.terminal(fun, left, right)
            last = T
            for t in sorted(set(o.exercise + dates) - {0}, reverse=True):
                s = solver.propagate(s, last - t)
                last = t
                if t in dates:
                    s = solver.mask(s, lo, hi)
                if t in o.exercise:
                    s = solver.exercise(s, fun, left, right)
            s = solver.propagate(s, last)
            self._cache[key] = s
        val = solver.value(self._cache[key], x, v)
        if 0 in o.exercise:
            val = max(val, float(fun(np.asarray(x))))
        return scale * val

    def price(self, contract, S, v):
        P = self.engine.params
        v = state(v)
        if (
            S <= 0
            or not np.isfinite(S)
            or not boundary(P)
            or P.premium != 0
            and v.sum() == 0
        ):
            raise ValueError("Invalid state or uncertified pricing measure")
        if isinstance(contract, Option):
            return self._value(contract, S, v)
        if isinstance(contract, Barrier):
            o = contract.option
            out = self._value(o, S, v, contract)
            if contract.knock == "in":
                return self._value(o, S, v) - out
            if contract.rebate:
                # Unit cash payoff; use constant terminal state, not digital payoff.
                solver = self.solver(False)
                key = (
                    "survival",
                    contract.option.maturity,
                    contract.monitoring,
                    contract.lower / contract.option.strike
                    if contract.lower is not None
                    else None,
                    contract.upper / contract.option.strike
                    if contract.upper is not None
                    else None,
                )
                x = np.log(S / o.strike)
                lo = (
                    None
                    if contract.lower is None
                    else np.log(contract.lower / o.strike)
                )
                hi = (
                    None
                    if contract.upper is None
                    else np.log(contract.upper / o.strike)
                )
                if 0 in contract.monitoring and (
                    (lo is not None and x <= lo) or (hi is not None and x >= hi)
                ):
                    surv = 0.0
                else:
                    if key not in self._cache:
                        s = solver.terminal(lambda x: np.ones_like(x), 1.0, 1.0)
                        last = o.maturity
                        for t in sorted(set(contract.monitoring) - {0}, reverse=True):
                            s = solver.mask(solver.propagate(s, last - t), lo, hi)
                            last = t
                        self._cache[key] = solver.propagate(s, last)
                    surv = solver.value(self._cache[key], x, v)
                out += contract.rebate * (np.exp(-P.r * o.maturity) - surv)
            return out
        if isinstance(contract, (list, tuple)) and all(
            isinstance(l, Leg) for l in contract
        ):
            return sum(l.quantity * self.price(l.contract, S, v) for l in contract)
        raise TypeError("Unsupported contract")

    def surface(self, contracts, S, v):
        return np.array([self.price(o, S, v) for o in contracts])

    def bounded_european(
        self, payoff, S, K, tau, v, left, right, stock=False, breaks=()
    ):
        """Custom bounded normalized payoff in log(S_T/K), with specified constant tails.
        Cash numeraire returns discounted payoff in cash units; stock numeraire returns
        S * expectation of the normalized payoff under Q^S, discounted at q.
        User is responsible for tail assumptions, boundedness and payoff scale.
        """
        if not boundary(self.engine.params) or (
            self.engine.params.premium != 0 and state(v).sum() == 0
        ):
            raise ValueError("Uncertified Q measure")
        if min(S, K) <= 0 or tau < 0:
            raise ValueError("Invalid contract inputs")
        x = np.log(S / K)
        scale = S if stock else 1.0
        if tau == 0:
            return scale * float(payoff(np.asarray(x)))
        s = self.solver(stock)
        a = s.terminal(payoff, left, right, breaks)
        return scale * s.value(s.propagate(a, tau), x, v)
