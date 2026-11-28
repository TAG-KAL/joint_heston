"""Occupancy-aware positive filtering benchmark with explicit exit budgets.
The positive Euler grid is not the canonical spectral solver. Rather than
mistaking the worst outer-grid row for the actual filter error, carry a second
kernel for paths never clipped to the variance grid. Both predictive and
observation-conditioned exit masses are measured on the SAME approximation.
No repair is silently accepted by the guarded workflow.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, roots_hermitenorm
from scipy.stats import gamma, poisson

from ..core.measure_change import drift
from .positive import PositiveHistory
from .positive_grid import GridDiagnostics, PositiveGridFilter


@dataclass(frozen=True)
class ExitDiagnostics:
    kernel: GridDiagnostics
    predictive_variance_exit: float
    conditioned_variance_exit: float
    predictive_return_loss: float
    worst_row_variance_exit: float

    def __getattr__(self, key):
        # Keep the v0.5 diagnostic field interface.
        return getattr(self.kernel, key)


class FilterAccuracyError(ValueError):
    pass


def variance_grid(P, counts=(9, 9), tail=1e-5, include=None, measure="P"):
    """Deterministic square-root-spaced variance grids, including supplied state.
    Gamma quantiles select upper limits; no claim that finite transition tails
    equal stationary marginal tails. A tiny positive lower endpoint retains the
    nondegenerate conditional return density used by the grid benchmark.
    """
    if len(counts) != 2 or min(counts) < 4 or not 0 < tail < 0.1:
        raise ValueError("Invalid grid controls")
    out = []
    for j, (f, n) in enumerate(zip(P.factors, counts)):
        s = f.s if measure == "P" else f.alpha / f.kappa_q
        lo = max(s * 1e-6, 1e-12)
        hi = gamma.ppf(1 - tail, f.k, scale=s)
        g = np.linspace(np.sqrt(lo), np.sqrt(hi), n) ** 2
        if include is not None:
            x = float(include[j])
            if x <= 0:
                raise ValueError("Positive initial state required for guarded grid")
            g = np.unique(np.r_[g, x])
        out.append(g)
    return tuple(out)


class GuardedGridFilter(PositiveGridFilter):
    def __init__(
        self,
        engine,
        counts=(9, 9),
        tail=1e-5,
        include=None,
        max_predictive_exit=0.02,
        max_conditioned_exit=0.05,
        max_predictive_loss=0.005,
        scheme="auto",
        return_interpolation="bin",
        **kw,
    ):
        if any(
            not 0 <= x <= 1
            for x in (max_predictive_exit, max_conditioned_exit, max_predictive_loss)
        ):
            raise ValueError("Invalid filter exit budgets")
        fixed = "variance_nodes" in kw and kw["variance_nodes"] is not None
        if "variance_nodes" not in kw:
            kw["variance_nodes"] = variance_grid(
                engine.params, counts, tail, include, kw.get("measure", "P")
            )
        # Total, safe and temporaries all use this budget per stored tensor.
        super().__init__(engine, **kw)
        self.fixed_nodes = fixed
        self.max_predictive_exit = max_predictive_exit
        self.max_conditioned_exit = max_conditioned_exit
        self.max_predictive_loss = max_predictive_loss
        self.safe_cache = {}
        self.raw_mass = {}
        if return_interpolation not in ("bin", "linear"):
            raise ValueError("Invalid return interpolation")
        self.return_interpolation = return_interpolation
        shapes = engine.params.arr("k")
        self.scheme = (
            ("implicit_sqrt" if np.all(shapes > 0.5) else "euler")
            if scheme == "auto"
            else scheme
        )
        if (
            self.scheme not in ("implicit_sqrt", "euler")
            or self.scheme == "implicit_sqrt"
            and np.any(shapes <= 0.5)
        ):
            raise ValueError("Implicit square-root scheme requires k_j>1/2")

    def _step_pair(self, t):
        P = self.engine.params
        grid = self.grid
        h = grid[1] - grid[0]
        edges = np.r_[grid - h / 2, grid[-1] + h / 2]
        g, w = roots_hermitenorm(self.shock_nodes)
        w /= np.sqrt(2 * np.pi)
        xy = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
        weights = np.outer(w, w).ravel()
        dB = xy @ np.linalg.cholesky(self.Cvv).T * np.sqrt(t)
        lam = P.lambda_p if self.measure == "P" else P.lambda_q
        mu = 0.0 if self.measure == "P" else P.mu_j_q
        nmax = int(poisson.isf(self.jump_tail, lam * t))
        counts = np.arange(nmax + 1)
        prob = poisson.pmf(counts, lam * t)
        tail = float(poisson.sf(nmax, lam * t))
        K = np.zeros((len(grid), self.n, self.n))
        safe = np.zeros_like(K)
        for i, v in enumerate(self.states):
            u = np.sqrt(v)
            d = drift(P, v, self.measure)
            var = float(u @ self.residual @ u) * t
            vn = v + d[1:] * t + P.arr("sigma") * u * dB
            if self.scheme == "implicit_sqrt":
                sig = P.arr("sigma")
                kap = P.arr("kappa_p" if self.measure == "P" else "kappa_q")
                A = 1 + kap * t / 2
                C = (P.arr("beta") / 2 - sig**2 / 8) * t
                y = u + sig * dB / 2
                root = np.sqrt(y * y + 4 * A * C)
                uu = np.empty_like(y)
                pos = y >= 0
                uu[pos] = ((y + root) / (2 * A))[pos]
                uu[~pos] = np.broadcast_to(2 * C, y.shape)[~pos] / (root - y)[~pos]
                vn = uu**2
            means = d[0] * t + (dB @ self.regression.T) @ u
            for m, wt, z in zip(means, weights, vn):
                dest, exited = self._weights(z)
                sd = np.sqrt(var + counts * P.sigma_j**2)
                density = (
                    np.maximum(
                        np.diff(ndtr((edges[:, None] - m - counts * mu) / sd), axis=0),
                        0.0,
                    )
                    @ prob
                )
                M = wt * density[:, None] * dest
                K[:, i, :] += M
                if not exited:
                    safe[:, i, :] += M
        return K, safe, tail

    def _convolve(self, K, A):
        n = len(self.grid)
        mid = n // 2
        Y = np.zeros_like(K)
        for k in range(n):
            shift = k - mid
            lo = max(0, -shift)
            hi = min(n, n - shift)
            if lo < hi:
                Y[lo + shift : hi + shift] += K[k] @ A[lo:hi]
        return Y

    def kernel(self, tau):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Positive observation duration required")
        if tau not in self.cache:
            A, B, tail = self._step_pair(tau / self.substeps)
            K = A.copy()
            safe = B.copy()
            for _ in range(1, self.substeps):
                K = self._convolve(K, A)
                safe = self._convolve(safe, B)
            mass = K.sum(axis=(0, 2))
            loss = float(np.max(abs(1 - mass)))
            exits = 1 - safe.sum(axis=(0, 2)) / mass
            if np.any(mass <= 0) or loss > self.max_mass_loss:
                raise FilterAccuracyError(
                    f"Worst-row return/Poisson loss {loss:.6g} exceeds grid budget"
                )
            h = self.grid[1] - self.grid[0]
            K = K / mass[None, :, None]
            safe = safe / mass[None, :, None]
            T = K.sum(0)
            D = GridDiagnostics(
                loss,
                loss,
                float(np.max(exits)),
                float(self.grid[-1]),
                len(self.grid),
                self.substeps,
                tail,
                0.0,
                loss,
            )
            self.cache[tau] = (K / h, D, T)
            self.safe_cache[tau] = safe / h
            self.raw_mass[tau] = mass
        return self.cache[tau]

    def _return_weights(self, r):
        h = self.grid[1] - self.grid[0]
        if not np.isfinite(r) or not self.grid[0] - h / 2 <= r <= self.grid[-1] + h / 2:
            raise FilterAccuracyError("Return outside guarded grid")
        if self.return_interpolation == "bin":
            return [
                (
                    int(
                        np.clip(
                            np.floor((r - self.grid[0]) / h + 0.5),
                            0,
                            len(self.grid) - 1,
                        )
                    ),
                    1.0,
                )
            ]
        y = np.clip((r - self.grid[0]) / h, 0, len(self.grid) - 1)
        j = min(int(y), len(self.grid) - 2)
        a = y - j
        return [(j, 1 - a), (j + 1, a)]

    def observation(self, r, tau):
        K = self.kernel(tau)[0]
        return sum(w * K[j] for j, w in self._return_weights(r))

    def run(self, returns, durations, p0, quote_loglikelihood=None):
        # Use the original finite-model forward/backward chain and calculate
        # clipped-path mass in the actual occupancy, before and after observation.
        r = np.asarray(returns, float)
        dt = np.broadcast_to(durations, r.shape)
        p = np.asarray(p0, float)
        hist = [p.copy()]
        ops = []
        zs = []
        ev = []
        ds = []
        if (
            r.ndim != 1
            or not len(r)
            or p.shape != (self.n,)
            or not np.isfinite(p).all()
            or min(p) < 0
            or not np.isclose(p.sum(), 1)
        ):
            raise ValueError("Normalized grid prior required")
        h = self.grid[1] - self.grid[0]
        for i, (x, t) in enumerate(zip(r, dt)):
            t = float(t)
            _K, D, _T = self.kernel(t)
            safe = self.safe_cache[t]
            A = self.observation(x, t).copy()
            B = sum(w * safe[j] for j, w in self._return_weights(x))
            mass = self.raw_mass[t]
            loss = float(p @ (1 - mass))
            pred = float(p @ (1 - h * safe.sum(axis=(0, 2))))
            shift = 0.0
            if quote_loglikelihood and i in quote_loglikelihood:
                logq = np.asarray(quote_loglikelihood[i](self.states), float)
                if (
                    logq.shape != (self.n,)
                    or np.isnan(logq).any()
                    or not np.isfinite(logq.max())
                ):
                    raise ValueError("Invalid quote likelihood")
                shift = float(logq.max())
                q = np.exp(logq - shift)
                A *= q[None, :]
                B *= q[None, :]
            y = A.T @ p
            z = float(y.sum())
            if z <= 0 or not np.isfinite(z):
                raise FilterAccuracyError("Nonpositive observation evidence")
            cond = float(np.clip(1 - np.sum(B.T @ p) / z, 0, 1))
            pred = float(np.clip(pred, 0, 1))
            loss = max(0.0, loss)
            d = ExitDiagnostics(D, pred, cond, loss, D.maximum_variance_grid_exit_mass)
            if (
                pred > self.max_predictive_exit
                or cond > self.max_conditioned_exit
                or loss > self.max_predictive_loss
            ):
                raise FilterAccuracyError(
                    f"Observation {i}: grid error budget exceeded (predictive exit {pred:.6g}, conditioned exit {cond:.6g}, return loss {loss:.6g})"
                )
            p = y / z
            hist.append(p.copy())
            ops.append(A)
            zs.append(z)
            ev.append(np.log(z) + shift)
            ds.append(d)
        beta = np.ones(self.n)
        sm = [None] * len(hist)
        sm[-1] = hist[-1]
        for i in range(len(ops) - 1, -1, -1):
            beta = ops[i] @ beta / zs[i]
            q = hist[i] * beta
            sm[i] = q / q.sum()
        H = np.array(hist)
        U = np.array(sm)

        def stats(x):
            m = x @ self.states
            d = self.states[None, :, :] - m[:, None, :]
            return m, np.einsum("tn,tni,tnj->tij", x, d, d)

        fm, fc = stats(H)
        smn, sc = stats(U)
        return PositiveHistory(
            float(sum(ev)),
            H,
            U,
            fm,
            smn,
            fc,
            sc,
            self.states,
            tuple(ds),
            np.asarray(ev),
            "POSITIVE_GRID_EXIT_BUDGET_MET_" + self.scheme.upper(),
        )
