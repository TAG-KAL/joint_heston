"""Q-measure Monte Carlo for the full correlated model (C.6.1-C.6.2).

Scheme: full-truncation Euler for (V1, V2), log-Euler for X, with drivers
(W1, B1, W2, B2) correlated by the 4x4 matrix C. Jumps are independent of the
diffusion and have constant intensity, so their sum over [0, tau] is sampled
exactly in one draw.

Four schemes advance on the *same* Brownian path:

- correlated model, step dt and step 2 dt (coarse increments are sums of
  pairs of fine ones);
- decoupled model (a = b = c12 = c21 = 0), same two steps, with the same
  standard normals pushed through its own Cholesky factor.

The decoupled model is a control variate with an exact Fourier price. Because
it shares most of the correlated scheme's time-step error, the controlled
estimator cancels most of the discretisation bias. The leftover is estimated
as |controlled(dt) - controlled(2 dt)| on the coupled path. That is
Richardson's error indicator for a first-order scheme, mostly free of
sampling noise. An acceptance test should allow ``z * stderr + bias``.
"""

from dataclasses import dataclass, replace

import numpy as np

from .fourier import european


@dataclass(frozen=True)
class MonteCarloResult:
    price: np.ndarray  # controlled estimate per strike, fine step
    stderr: np.ndarray
    bias: np.ndarray  # |controlled(dt) - controlled(2 dt)| on coupled paths
    raw_price: np.ndarray  # uncontrolled estimate, for diagnostics
    raw_stderr: np.ndarray
    paths: int
    steps: int

    def tolerance(self, z=4.0):
        return z * self.stderr + self.bias


def decoupled(P):
    return replace(P, a=0.0, b=0.0, c12=0.0, c21=0.0)


class _Scheme:
    def __init__(self, P, v0, paths):
        self.L = np.linalg.cholesky(np.asarray(P.C, float))
        f1, f2 = P.factor1, P.factor2
        self.beta = np.array([f1.kappa_p * f1.theta_p, f2.kappa_p * f2.theta_p])
        self.kappa = np.array([f1.kappa_q, f2.kappa_q])
        self.sigma = np.array([f1.sigma, f2.sigma])
        chi = P.lambda_q * np.expm1(P.mu_j_q + P.sigma_j**2 / 2)
        self.mu = P.r - P.q - chi
        self.a = P.a
        self.V = np.broadcast_to(np.asarray(v0, float), (paths, 2)).copy()
        self.X = np.zeros(paths)

    def step(self, eps, dt):
        """Advance by dt with iid standard normals eps of shape (paths, 4)."""
        dB = eps @ self.L.T * np.sqrt(dt)
        Vp = np.maximum(self.V, 0.0)
        u = np.sqrt(Vp)
        self.X += (self.mu - 0.5 * Vp.sum(1) - self.a * u[:, 0] * u[:, 1]) * dt
        self.X += u[:, 0] * dB[:, 0] + u[:, 1] * dB[:, 2]
        self.V += (self.beta - self.kappa * Vp) * dt + self.sigma * u * dB[:, [1, 3]]


def _batch(P, S, K, tau, v0, steps, paths, rng, kind, control):
    """Return per-strike sums needed for controlled estimates at both steps."""
    fine = [_Scheme(P, v0, paths), _Scheme(decoupled(P), v0, paths)]
    coarse = [_Scheme(P, v0, paths), _Scheme(decoupled(P), v0, paths)]
    dt = tau / steps
    for _ in range(steps // 2):
        e1 = rng.standard_normal((paths, 4))
        e2 = rng.standard_normal((paths, 4))
        for s in fine:
            s.step(e1, dt)
            s.step(e2, dt)
        for s in coarse:
            s.step((e1 + e2) / np.sqrt(2.0), 2 * dt)
    count = rng.poisson(P.lambda_q * tau, paths)
    jump = count * P.mu_j_q + np.sqrt(count) * P.sigma_j * rng.standard_normal(paths)
    disc = np.exp(-P.r * tau)
    sign = 1.0 if kind == "call" else -1.0

    def payoff(scheme):
        return disc * np.maximum(sign * (S * np.exp(scheme.X + jump)[None] - K), 0.0)

    return [(payoff(y), payoff(c)) for y, c in (fine, coarse)]


def _controlled(y, c, control):
    yc, cc = y - y.mean(1, keepdims=True), c - c.mean(1, keepdims=True)
    var = (cc * cc).mean(1)
    beta = np.divide((yc * cc).mean(1), var, out=np.zeros_like(var), where=var > 0)
    return y - beta[:, None] * (c - control[:, None])


def simulate_european(
    P,
    S,
    strikes,
    tau,
    v0,
    *,
    kind="put",
    paths=200_000,
    steps=200,
    seed=20261127,
    batch=25_000,
):
    """Controlled MC prices for several strikes, with stderr and time-step bias."""
    if steps % 2:
        raise ValueError("steps must be even (coarse level uses 2 dt)")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    K = np.atleast_1d(np.asarray(strikes, float))[:, None]
    control = np.array([european(decoupled(P), S, k, tau, v0, kind) for k in K[:, 0]])
    rng = np.random.default_rng(seed)
    fine_c, coarse_c, fine_y = [], [], []
    for start in range(0, paths, batch):
        m = min(batch, paths - start)
        (yf, cf), (yc, cc) = _batch(P, S, K, tau, v0, steps, m, rng, kind, control)
        # Control coefficient is estimated per batch; the bias it adds is O(1/batch).
        fine_c.append(_controlled(yf, cf, control))
        coarse_c.append(_controlled(yc, cc, control))
        fine_y.append(yf)
    fine_c = np.concatenate(fine_c, 1)
    coarse_c = np.concatenate(coarse_c, 1)
    fine_y = np.concatenate(fine_y, 1)
    n = fine_c.shape[1]
    return MonteCarloResult(
        price=fine_c.mean(1),
        stderr=fine_c.std(1, ddof=1) / np.sqrt(n),
        bias=np.abs(fine_c.mean(1) - coarse_c.mean(1)),
        raw_price=fine_y.mean(1),
        raw_stderr=fine_y.std(1, ddof=1) / np.sqrt(n),
        paths=n,
        steps=steps,
    )
