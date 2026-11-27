"""Common scenario simulation for filtering benchmarks, gains and path payoffs.
Full-truncation Euler, exact Poisson counts/marks per step; not exact CIR sampling.
"""

from dataclasses import dataclass

import numpy as np

from ..admissibility import boundary
from ..model import state
from .measure_change import drift, log_density_increment


@dataclass(frozen=True)
class StatePaths:
    times: np.ndarray
    spot: np.ndarray
    variance: np.ndarray
    integrated: np.ndarray  # cumulative I1, I2, I_cross
    jump_squares: np.ndarray
    log_density: np.ndarray | None
    measure: str

    @property
    def paths(self):
        return self.spot.shape[0]

    def realized_variance(self, P):
        return (
            self.integrated[..., 0]
            + self.integrated[..., 1]
            + 2 * P.a * self.integrated[..., 2]
            + self.jump_squares
        )


def simulate_states(
    P, S, v, T, paths=2048, steps=64, measure="P", seed=0, density=False, times=None
):
    if (
        measure not in ("P", "Q")
        or S <= 0
        or not np.isfinite([S, T]).all()
        or T <= 0
        or paths < 2
        or steps < 1
    ):
        raise ValueError("Invalid scenario inputs")
    if (measure == "Q" or density) and not boundary(P):
        raise ValueError("Measure change boundary not certified")
    t = np.linspace(0, T, steps + 1) if times is None else np.asarray(times, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or not np.isclose(t[-1], T)
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid time grid")
    n = len(t)
    rng = np.random.default_rng(seed)
    C = np.linalg.cholesky(P.C)
    V = np.broadcast_to(state(v), (paths, 2)).copy()
    X = np.full(paths, np.log(S))
    spot = np.empty((paths, n))
    var = np.empty((paths, n, 2))
    I = np.zeros((paths, n, 3))
    J = np.zeros((paths, n))
    ell = np.zeros((paths, n)) if density else None
    spot[:, 0] = S
    var[:, 0] = V
    sig = P.arr("sigma")
    lam = P.lambda_p if measure == "P" else P.lambda_q
    mu = 0.0 if measure == "P" else P.mu_j_q
    for j, dt in enumerate(np.diff(t), 1):
        pos = np.maximum(V, 0)
        u = np.sqrt(pos)
        dB = rng.standard_normal((paths, 4)) @ C.T * np.sqrt(dt)
        N = rng.poisson(lam * dt, paths)
        marks = N * mu + np.sqrt(N) * P.sigma_j * rng.standard_normal(paths)
        # Given sum, Gaussian mark squares = sum^2/N + sigma^2*chi-square(N-1).
        # This preserves joint law of jump sum and quadratic variation.
        js = np.divide(marks**2, N, out=np.zeros(paths), where=N > 0)
        ix = N > 1
        js[ix] += P.sigma_j**2 * rng.chisquare(N[ix] - 1)
        if density:
            ell[:, j] = ell[:, j - 1] + log_density_increment(
                P, pos, dB, N, marks, dt, measure
            )
        D = drift(P, pos, measure)
        X += D[:, 0] * dt + (u * dB[:, [0, 2]]).sum(-1) + marks
        V += D[:, 1:] * dt + sig * u * dB[:, [1, 3]]
        spot[:, j] = np.exp(X)
        var[:, j] = np.maximum(V, 0)
        I[:, j] = I[:, j - 1] + dt * np.column_stack([pos, u.prod(-1)])
        J[:, j] = J[:, j - 1] + js
    if not np.isfinite(spot).all():
        raise FloatingPointError("Scenario stock overflow")
    return StatePaths(t, spot, var, I, J, ell, measure)
