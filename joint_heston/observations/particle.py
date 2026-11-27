"""Positive-weight physical particle filter with conditional Gaussian return likelihood.
CIR variance paths use full-truncation Euler. Brownian return residual integrated
analytically conditional on variance shocks; centered Gaussian Poisson marks
integrated by a truncated, renormalized Poisson mixture (tail tolerance explicit).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import poisson

from ..model import state


@dataclass
class FilterResult:
    log_likelihood: float
    means: np.ndarray
    effective_sizes: np.ndarray
    particles: np.ndarray
    weights: np.ndarray
    smoothed_means: np.ndarray | None = None
    trajectory_particles: np.ndarray | None = None
    trajectory_weights: np.ndarray | None = None


class ParticleFilter:
    def __init__(self, P, particles=2048, substeps=8, seed=0, jump_tail=1e-12):
        if particles < 2 or substeps < 1 or not 0 < jump_tail < 1:
            raise ValueError("Invalid filter controls")
        self.P = P
        self.n = particles
        self.substeps = substeps
        self.seed = seed
        self.tail = jump_tail

    def run(self, returns, durations, v0, quotes=None, smooth=False):
        P = self.P
        r = np.asarray(returns, float)
        dts = np.broadcast_to(durations, r.shape)
        rng = np.random.default_rng(self.seed)
        if np.any(dts <= 0) or not np.isfinite(r).all() or not np.isfinite(dts).all():
            raise ValueError("Invalid returns/durations")
        v = np.asarray(v0, float)
        V = (
            np.broadcast_to(state(v), (self.n, 2)).copy()
            if v.shape == (2,)
            else v.copy()
        )
        if V.shape != (self.n, 2) or not np.isfinite(V).all() or np.any(V < 0):
            raise ValueError("Invalid initial particle cloud")
        idx = [0, 2]
        vid = [1, 3]
        C = P.C
        B = C[np.ix_(vid, vid)]
        A = C[np.ix_(idx, vid)] @ np.linalg.inv(B)
        R = C[np.ix_(idx, idx)] - A @ C[np.ix_(vid, idx)]
        chol = np.linalg.cholesky(B)
        sig = P.arr("sigma")
        kap = P.arr("kappa_p")
        beta = P.arr("beta")
        ll = 0.0
        means = []
        ess = []
        w = np.ones(self.n) / self.n
        clouds = []
        parents = []
        history_weights = []
        for i, (ret, T) in enumerate(zip(r, dts)):
            # Resample each observation; common random numbers for repeat runs.
            parent = rng.choice(self.n, self.n, p=w)
            V = V[parent].copy()
            mu = np.zeros(self.n)
            var = np.zeros(self.n)
            dt = T / self.substeps
            for _ in range(self.substeps):
                pos = np.maximum(V, 0)
                u = np.sqrt(pos)
                z = rng.standard_normal((self.n, 2)) @ chol.T * np.sqrt(dt)
                mu += (P.m - 0.5 * pos.sum(1)) * dt + (u * (z @ A.T)).sum(1)
                var += np.einsum("ni,ij,nj->n", u, R, u) * dt
                V += (beta - kap * pos) * dt + sig * u * z
            V = np.maximum(V, 0)
            kmax = int(poisson.isf(self.tail, P.lambda_p * T))
            ks = np.arange(kmax + 1)
            logp = poisson.logpmf(ks, P.lambda_p * T)
            logp -= logsumexp(logp)
            vv = var[:, None] + ks[None, :] * P.sigma_j**2
            if np.any(var <= 0):
                raise ValueError(
                    "Degenerate conditional return variance; use positive starting states or more substeps"
                )
            lw = logsumexp(
                logp - 0.5 * (np.log(2 * np.pi * vv) + (ret - mu[:, None]) ** 2 / vv),
                axis=1,
            )
            if quotes is not None and i in quotes:
                # Callback returns log likelihood of derivative/funding observations per particle.
                add = np.asarray(quotes[i](V), float)
                if add.shape != (self.n,) or np.any(np.isnan(add)):
                    raise ValueError("Invalid quote log likelihood")
                lw += add
            z = logsumexp(lw)
            if not np.isfinite(z):
                raise ValueError("Degenerate particle weights")
            ll += z - np.log(self.n)
            w = np.exp(lw - z)
            means.append(w @ V)
            ess.append(1 / (w @ w))
            if smooth:
                clouds.append(V.copy())
                parents.append(parent)
                history_weights.append(w.copy())
        sm = None
        if smooth and clouds:
            idx = np.arange(self.n)
            sm = np.empty((len(clouds), 2))
            for j in range(len(clouds) - 1, -1, -1):
                sm[j] = w @ clouds[j][idx]
                idx = parents[j][idx]
        return FilterResult(
            float(ll),
            np.asarray(means),
            np.asarray(ess),
            V,
            w,
            sm,
            np.array(clouds) if smooth else None,
            np.array(history_weights) if smooth else None,
        )
