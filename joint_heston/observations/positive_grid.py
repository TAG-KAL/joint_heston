"""Independent positive real-space Markov approximation.
Gauss-Hermite integration of the variance drivers, conditional Gaussian/Poisson
return bins, interpolation on a nonnegative variance grid, and direct (not FFT)
return-bin convolution for substeps. This is an Euler/grid validation alternative,
not a positivity proof for the direct Laguerre Galerkin semigroup.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr, roots_genlaguerre, roots_hermitenorm
from scipy.stats import poisson

from ..admissibility import boundary
from .positive import PositiveReturnFilter


@dataclass(frozen=True)
class GridDiagnostics:
    maximum_raw_mass_error: float
    maximum_return_mass_loss: float
    maximum_variance_grid_exit_mass: float
    return_extent: float
    grid_points: int
    substeps: int
    jump_tail_probability: float
    maximum_negative_mass: float = 0.0
    maximum_repair_l1: float = 0.0


class PositiveGridFilter(PositiveReturnFilter):
    def __init__(
        self,
        engine,
        return_extent=1.2,
        return_points=201,
        shock_nodes=5,
        substeps=1,
        jump_tail=1e-10,
        max_mass_loss=0.01,
        max_entries=5_000_000,
        measure="P",
        variance_nodes=None,
    ):
        if (
            not np.isfinite([return_extent, jump_tail, max_mass_loss]).all()
            or return_extent <= 0
            or return_points < 9
            or return_points % 2 != 1
            or shock_nodes < 3
            or substeps < 1
            or not 0 < jump_tail < 1
            or max_mass_loss < 0
            or measure not in ("P", "Q")
        ):
            raise ValueError("Invalid positive grid settings")
        self.engine = engine
        self.grid = np.linspace(-return_extent, return_extent, return_points)
        self.shock_nodes = shock_nodes
        self.substeps = substeps
        self.jump_tail = jump_tail
        self.max_mass_loss = max_mass_loss
        self.measure = measure
        self.cache = {}
        P = engine.params
        self.fixed_nodes = variance_nodes is not None
        if measure == "Q" and not boundary(P):
            raise ValueError("Uncertified pricing measure")
        if variance_nodes is None:
            self.nodes = tuple(
                np.r_[max(1e-12, b.s * 1e-4), b.s * roots_genlaguerre(b.n, b.k - 1)[0]]
                for b in engine.bases
            )
        else:
            self.nodes = tuple(np.asarray(g, float) for g in variance_nodes)
        if len(self.nodes) != 2 or any(
            g.ndim != 1
            or len(g) < 2
            or np.any(g <= 0)
            or np.any(np.diff(g) <= 0)
            or not np.isfinite(g).all()
            for g in self.nodes
        ):
            raise ValueError("Two strictly positive increasing variance grids required")
        a, b = np.meshgrid(*self.nodes, indexing="ij")
        self.states = np.column_stack([a.ravel(order="F"), b.ravel(order="F")])
        self.n = len(self.states)
        if return_points * self.n**2 > max_entries:
            raise ValueError("Positive grid storage budget exceeded")
        W = [0, 2]
        B = [1, 3]
        self.Cvv = P.C[np.ix_(B, B)]
        self.Cwv = P.C[np.ix_(W, B)]
        self.regression = np.linalg.solve(self.Cvv, self.Cwv.T).T
        self.residual = P.C[np.ix_(W, W)] - self.regression @ self.Cwv.T

    def _weights(self, v):
        weights = []
        exited = False
        for x, g in zip(v, self.nodes):
            if x < g[0] or x > g[-1]:
                exited = True
            x = np.clip(x, g[0], g[-1])
            j = min(np.searchsorted(g, x, side="right") - 1, len(g) - 2)
            w = (x - g[j]) / (g[j + 1] - g[j])
            a = np.zeros(len(g))
            a[j : j + 2] = [1 - w, w]
            weights.append(a)
        return np.kron(weights[1], weights[0]), exited

    def _one_step(self, t):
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
        exit_mass = np.zeros(self.n)
        from ..core.measure_change import drift

        for i, v in enumerate(self.states):
            u = np.sqrt(v)
            d = drift(P, v, self.measure)
            variance = float(u @ self.residual @ u) * t
            vn = v + d[1:] * t + P.arr("sigma") * u * dB
            means = d[0] * t + (dB @ self.regression.T) @ u
            for j, (m, wt, z) in enumerate(zip(means, weights, vn)):
                dest, exited = self._weights(z)
                exit_mass[i] += wt * exited
                sd = np.sqrt(variance + counts * P.sigma_j**2)
                cdf = ndtr((edges[:, None] - m - counts * mu) / sd)
                density = np.maximum(np.diff(cdf, axis=0), 0.0) @ prob
                K[:, i, :] += wt * density[:, None] * dest
        return K, float(exit_mass.max()), tail

    def kernel(self, tau):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Positive observation duration required")
        if tau not in self.cache:
            A, exit_mass, tail = self._one_step(tau / self.substeps)
            K = A.copy()
            n = len(self.grid)
            mid = n // 2
            for _ in range(1, self.substeps):
                Y = np.zeros_like(K)
                # Direct discrete convolution of hidden-state transition matrices.
                for k in range(n):
                    shift = k - mid
                    lo = max(0, -shift)
                    hi = min(n, n - shift)
                    if lo < hi:
                        Y[lo + shift : hi + shift] += K[k] @ A[lo:hi]
                K = Y
            mass = K.sum(axis=(0, 2))
            loss = float(np.max(abs(1 - mass)))
            if np.any(mass <= 0) or loss > self.max_mass_loss:
                raise ValueError(
                    f"Positive grid return/Poisson mass loss {loss:.6g}; expand grid or refine"
                )
            # Conditional normalization over retained finite return support is explicit.
            K = K / mass[None, :, None]
            T = K.sum(0)
            h = self.grid[1] - self.grid[0]
            D = GridDiagnostics(
                loss,
                loss,
                exit_mass,
                float(self.grid[-1]),
                len(self.grid),
                self.substeps,
                tail,
                0.0,
                loss,
            )
            self.cache[tau] = (K / h, D, T)
        return self.cache[tau]

    def observation(self, r, tau):
        h = self.grid[1] - self.grid[0]
        if not np.isfinite(r) or not self.grid[0] - h / 2 <= r <= self.grid[-1] + h / 2:
            raise ValueError("Observed return outside positive grid bins")
        j = int(np.clip(np.floor((r - self.grid[0]) / h + 0.5), 0, len(self.grid) - 1))
        return self.kernel(tau)[0][j]

    def run(self, *args, **kw):
        return replace(
            super().run(*args, **kw), status="POSITIVE_EULER_GRID_APPROXIMATION"
        )
