"""Real-space Laguerre observation operator; finite density approximation may be signed."""

import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..direct import LogLaguerre
from ..pricing.realspace import RealGenerator


class DirectReturnFilter:
    """One propagated density kernel per distinct duration; no Fourier inversion.
    Dense/multiple-RHS reference implementation for small variance cutoffs.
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
    ):
        self.engine = engine
        self.log = LogLaguerre(log_modes, log_scale)
        self.generator = RealGenerator(engine, self.log, measure, jump_nodes=jump_nodes)
        self.G = self.generator.G
        self.n = engine.n**2
        self.cache = {}
        if self.G.size * self.n > max_entries:
            raise ValueError("Return kernel exceeds configured storage budget")

    def kernel(self, tau):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Positive observation duration required")
        if tau not in self.cache:
            x = np.kron(self.log.values(0.0)[:, None], np.eye(self.n))
            G = self.G
            y = expm_multiply(tau * G.linear(), x, traceA=tau * G.trace)
            self.cache[tau] = y.reshape((self.n, self.log.dim, self.n), order="F")
        return self.cache[tau]

    def observation(self, r, tau):
        if not np.isfinite(r):
            raise ValueError("Nonfinite return")
        return np.einsum("ikj,k->ij", self.kernel(tau), self.log.values(-r))

    def run(self, returns, durations, p0, quote_updates=None):
        r = np.asarray(returns, float)
        dt = np.broadcast_to(durations, r.shape)
        p = np.asarray(p0, float).ravel(order="F").copy()
        if len(p) != self.n or abs(p[0] - 1) > 1e-8:
            raise ValueError("Normalized initial basis moments required")
        ll = 0.0
        history = []
        for i, (x, t) in enumerate(zip(r, dt)):
            q = self.observation(x, t).T @ p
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
