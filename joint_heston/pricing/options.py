"""European, Bermudan, grid-American, digital and discretely monitored barrier prices.

European vanilla calls are priced from the cash-numeraire put by exact put-call
parity, so a call and put surface shares one propagation per maturity.
"""

from dataclasses import replace

import numpy as np

from ..admissibility import boundary
from ..contracts.options import Barrier, Leg, Option
from ..model import state
from .realspace import EventSolver


class _StateCache(dict):
    """Propagated states by contract key.

    A missing plain European key is built on demand, so callers that read the
    stock-numeraire state of a parity-priced call still find it.
    """

    def __init__(self, pricer):
        super().__init__()
        self.pricer = pricer

    def __missing__(self, key):
        kind, payoff, T, exercise, dates, lo, hi, stock = key
        if exercise or dates or lo is not None or hi is not None:
            raise KeyError(key)
        o = Option(1.0, T, kind, payoff)
        if self.pricer._payoff(o)[0] != stock:
            raise KeyError(key)
        return self.pricer._european_state(o)


class OptionPricer:
    """Bounded-payoff option prices on the real-space event solvers.

    call_parity=True (default) prices European vanilla calls as the
    cash-numeraire put plus S exp(-qT) - K exp(-rT): one propagation per
    maturity for both kinds and exact parity. Derivative consumers use the
    put's state; the offset is constant in the natural coordinates.
    """

    def __init__(self, engine, *, call_parity=True, **settings):
        self.engine = engine
        self.call_parity = call_parity
        self.settings = settings
        self._solvers = {}
        self._cache = _StateCache(self)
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
            if self._parity(o):
                o = replace(o, kind="put")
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

    def _parity(self, o):
        """Whether a European vanilla call is priced from the put by parity."""
        return (
            self.call_parity
            and o.payoff == "vanilla"
            and o.kind == "call"
            and not o.exercise
            and self.solver(False).generator.return_weight == 1
        )

    def parity_offset(self, o, S):
        """C - P = S exp(-qT) - K exp(-rT); the Q forward is a martingale."""
        P = self.engine.params
        return S * np.exp(-P.q * o.maturity) - o.strike * np.exp(-P.r * o.maturity)

    def _european_state(self, o):
        """Propagated plain European state, chained from an earlier maturity.

        The affine source is time-independent, so the semigroup carries a cached
        state at T0 < T to T with one propagation over T - T0.
        """
        stock, fun, left, right = self._payoff(o)
        T = o.maturity
        key = (o.kind, o.payoff, T, (), (), None, None, stock)
        if key in self._cache:
            return self._cache[key]
        solver = self.solver(stock)
        earlier = [
            k[2]
            for k in self._cache
            if len(k) == 8 and k[:2] == key[:2] and k[3:] == key[3:] and k[2] < T
        ]
        if earlier:
            T0 = max(earlier)
            s = solver.propagate(self._cache[(*key[:2], T0, *key[3:])], T - T0)
        else:
            s = solver.propagate(solver.terminal(fun, left, right), T)
        self._cache[key] = s
        return s

    def _value(self, o, S, v, barrier=None):
        if barrier is None and self._parity(o):
            return self._value(replace(o, kind="put"), S, v) + self.parity_offset(o, S)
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
        if not o.exercise and not dates:
            self._european_state(o)
        elif key not in self._cache:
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
        # Ascending maturities let each European state chain from the last.
        order = sorted(
            range(len(contracts)),
            key=lambda i: (
                contracts[i].maturity if isinstance(contracts[i], Option) else np.inf
            ),
        )
        out = np.empty(len(contracts))
        for i in order:
            out[i] = self.price(contracts[i], S, v)
        return out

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
