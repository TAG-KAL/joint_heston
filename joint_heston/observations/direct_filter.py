"""Real-space Laguerre observation operator; finite density approximation may be signed."""

from collections import Counter, OrderedDict

import numpy as np

from ..direct import LogLaguerre
from ..pricing.realspace import RealGenerator


class DirectReturnFilter:
    """Finite Laguerre observation operators, in kernel or posterior-directed form.
    The backward terminal delta is at zero and evaluated at initial x=-return.
    """

    def __init__(
        self,
        engine,
        log_modes=20,
        log_scale=8.0,
        jump_nodes=48,
        max_entries=5_000_000,
        measure="P",
        *,
        observation_method="kernel",
        propagation="auto",
        jump_method="real",
    ):
        self.engine = engine
        if observation_method not in (
            "kernel",
            "directed",
            "compressed",
            "auto",
            "fourier",
        ):
            raise ValueError("Unknown return observation method")
        if np.isnan(max_entries) or max_entries < 1:
            raise ValueError("Expected a positive storage budget")
        self.observation_method = observation_method
        self.max_entries = max_entries
        self.log = LogLaguerre(log_modes, log_scale, jump_method)
        self.generator = RealGenerator(
            engine, self.log, measure, jump_nodes=jump_nodes, propagation=propagation
        )
        self.n = engine.variance_size
        self.cache = OrderedDict()
        self.fourier = None
        if observation_method == "fourier":
            from .fourier import FourierObservation

            self.fourier = FourierObservation(self)
        if (
            observation_method == "kernel"
            and self.generator.size * self.n > max_entries
        ):
            raise ValueError("Return kernel exceeds configured storage budget")

    @property
    def G(self):
        return self.generator.G

    @G.setter
    def G(self, value):
        self.generator.G = value
        self.cache.clear()

    def _trim_kernel_cache(self, available):
        entries = self.generator.size * self.n
        while len(self.cache) * entries > available and self.cache:
            self.cache.popitem(last=False)

    def kernel(self, tau):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Positive observation duration required")
        if self.generator.size * self.n > self.max_entries:
            raise ValueError("Return kernel exceeds configured storage budget")
        if tau in self.cache:
            self.cache.move_to_end(tau)
        else:
            self._trim_kernel_cache(self.max_entries - self.generator.size * self.n)
            x = np.kron(self.log.values(0.0)[:, None], np.eye(self.n))
            y = self.generator.exponential(x, tau)
            self.cache[tau] = y.reshape((self.n, self.log.dim, self.n), order="F")
        return self.cache[tau]

    def observation(self, r, tau):
        if not np.isfinite(r):
            raise ValueError("Nonfinite return")
        if self.fourier is not None:
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError("Positive observation duration required")
            return self.fourier.matrix(r, tau)
        if self.observation_method != "kernel":
            A = self._observation_plan([r], [tau])(0)
            if A is None:
                # A caller explicitly requesting a matrix can still avoid the 3D kernel.
                A = np.empty((self.n, self.n))
                block = int(max(1, min(self.n, self.max_entries / self.generator.size)))
                for j in range(0, self.n, block):
                    idx = np.arange(j, min(j + block, self.n))
                    basis = np.zeros((self.n, len(idx)))
                    basis[idx, np.arange(len(idx))] = 1
                    A[:, idx] = self.observation_action(r, tau, basis, False)
            return A
        return np.einsum("ikj,k->ij", self.kernel(tau), self.log.values(-r))

    def observation_action(self, r, tau, v, transpose=True):
        """Apply an observation or its transpose without constructing the kernel."""
        v = np.asarray(v)
        if (
            v.ndim not in (1, 2)
            or v.shape[0] != self.n
            or not np.isfinite(r)
            or not np.isfinite(tau)
            or tau <= 0
        ):
            raise ValueError("Invalid return, duration or variance coefficients")
        if self.fourier is not None:
            A = self.fourier.matrix(r, tau)
            return ((A.T if transpose else A) @ v.reshape(self.n, -1)).reshape(v.shape)
        ev, delta = self.log.values(-r), self.log.values(0.0)
        start, end = (ev, delta) if transpose else (delta, ev)
        x = np.kron(start[:, None], v.reshape(self.n, -1))
        y = self.generator.exponential(x, tau, adjoint=transpose)
        return (end @ y.reshape(self.log.dim, -1)).reshape(v.shape)

    def _component_observation_plan(
        self, returns, durations, components, propagate, full_kernel
    ):
        """Return an indexed observation lookup, reusable for the backward pass.

        propagate(seed, t) yields native exponential-action columns for each
        Taylor component. full_kernel(t) yields their full (variance, log,
        terminal variance) tensors. The entry budget covers retained compressed
        matrices and propagated columns, excluding exponential solver workspace.
        """
        returns = np.asarray(returns, float)
        durations = np.broadcast_to(durations, returns.shape)
        if (
            returns.ndim != 1
            or not np.isfinite(returns).all()
            or not np.isfinite(durations).all()
            or np.any(durations <= 0)
        ):
            raise ValueError(
                "Finite returns and positive finite observation durations required"
            )
        full_entries = components * self.generator.size * self.n
        counts = Counter(durations)
        compressed, kernels = {}, OrderedDict()
        compressed_entries = 0
        remaining = self.max_entries
        methods = {}
        for t, count in counts.items():
            method = self.observation_method
            if method == "auto":
                if count == 1 and (components != 1 or t not in self.cache):
                    method = "directed"
                elif full_entries <= remaining:
                    method = "kernel"
                    remaining -= full_entries
                else:
                    method = "compressed"
            methods[t] = method
            if method == "kernel" and full_entries > self.max_entries:
                raise ValueError(
                    "Return kernel components exceed configured storage budget"
                )
            if method != "compressed":
                continue
            values = np.unique(returns[durations == t])
            cost = components * len(values) * self.n**2
            block = int(
                min(self.n, (remaining - cost) / (components * self.generator.size))
            )
            if block < 1:
                methods[t] = "directed"
                continue
            self._trim_kernel_cache(
                self.max_entries
                - compressed_entries
                - cost
                - block * components * self.generator.size
            )
            compressed.update(
                self._compress_duration(t, values, components, block, propagate)
            )
            remaining -= cost
            compressed_entries += cost
        available = self.max_entries - compressed_entries

        def at(index):
            r, t = returns[index], durations[index]
            if methods[t] == "directed":
                return None
            if methods[t] == "compressed":
                return compressed[r, t]
            if components == 1:
                # The ordinary kernel already lives in the filter's duration cache.
                if t not in self.cache:
                    self._trim_kernel_cache(available - full_entries)
                arrays = full_kernel(t)
            else:
                # These kernels belong to the current structural direction only.
                if t not in kernels:
                    while (len(kernels) + 1) * full_entries > available and kernels:
                        kernels.popitem(last=False)
                    self._trim_kernel_cache(
                        available - (len(kernels) + 1) * full_entries
                    )
                    kernels[t] = full_kernel(t)
                kernels.move_to_end(t)
                arrays = kernels[t]
            row = self.log.values(-r)
            return tuple(np.einsum("ikj,k->ij", a, row) for a in arrays)

        return at

    @staticmethod
    def _check_observations(returns, durations):
        returns = np.asarray(returns, float)
        durations = np.broadcast_to(durations, returns.shape)
        if (
            returns.ndim != 1
            or not np.isfinite(returns).all()
            or not np.isfinite(durations).all()
            or np.any(durations <= 0)
        ):
            raise ValueError(
                "Finite returns and positive finite observation durations required"
            )

    def _compress_duration(self, t, values, components, block, propagate):
        rows = np.array([self.log.values(-r) for r in values])
        matrices = np.empty((len(values), components, self.n, self.n))
        delta = self.log.values(0.0)[:, None]
        for j in range(0, self.n, block):
            stop = min(j + block, self.n)
            basis = np.zeros((self.n, stop - j))
            basis[j:stop] = np.eye(stop - j)
            seed = np.kron(delta, basis)
            for k, y in enumerate(propagate(seed, t)):
                matrices[:, k, :, j:stop] = (
                    rows @ y.reshape(self.log.dim, -1)
                ).reshape(len(values), self.n, -1)
            # Free the last view of this Taylor block before the next solve.
            del y
        return {(r, t): a for r, a in zip(values, matrices)}

    def _observation_plan(self, returns, durations):
        if self.fourier is not None:
            self._check_observations(returns, durations)
            plan = self.fourier.plan(returns, durations)
            return lambda index: plan(index)[0]
        matrices = self._component_observation_plan(
            returns,
            durations,
            1,
            lambda X, t: (self.generator.exponential(X, t),),
            lambda t: (self.kernel(t),),
        )

        def at(index):
            result = matrices(index)
            return None if result is None else result[0]

        return at

    def run(self, returns, durations, p0, quote_updates=None):
        r = np.asarray(returns, float)
        dt = np.broadcast_to(durations, r.shape)
        p = np.asarray(p0, float).ravel(order="F").copy()
        if len(p) != self.n or abs(p[0] - 1) > 1e-8:
            raise ValueError("Normalized initial basis moments required")
        ll = 0.0
        history = []
        observation = self._observation_plan(r, dt)
        for i, (x, t) in enumerate(zip(r, dt)):
            A = observation(i)
            q = self.observation_action(x, t, p) if A is None else A.T @ p
            Z = q[0]
            if not np.isfinite(Z) or Z <= 0:
                raise ValueError(
                    f"Nonpositive spectral likelihood at observation {i}; refine or use particle filter"
                )
            p = q / Z
            ll += np.log(Z)
            if quote_updates is not None and i in quote_updates:
                A = np.asarray(quote_updates[i])
                q = A.T @ p
                Z = q[0]
                if not np.isfinite(Z) or Z <= 0:
                    raise ValueError("Nonpositive spectral quote likelihood")
                p = q / Z
                ll += np.log(Z)
            history.append(p.copy())
        return p, float(ll), np.asarray(history)

    def smooth(self, returns, durations, p0, quote_updates=None):
        from .smoothing import filter_and_smooth

        return filter_and_smooth(self, returns, durations, p0, quote_updates)
