"""Direct spectral joint observation likelihood, filtering and smoothing.
The finite operator can be signed. Never clamp a negative evidence or label a
signed moment sequence as a positive posterior distribution.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, roots_genlaguerre


@dataclass(frozen=True)
class SpectralHistory:
    log_likelihood: float
    filtered: np.ndarray
    smoothed: np.ndarray
    filtered_means: np.ndarray
    smoothed_means: np.ndarray
    filtered_covariances: np.ndarray
    smoothed_covariances: np.ndarray
    log_evidence: np.ndarray
    minimum_covariance_eigenvalue: float
    status: str


def quote_operator(engine, log_likelihood, nodes=None):
    """Project a nonnegative measurement likelihood; return operator and log scale.
    Subtract maximum log-likelihood before exponentiation to avoid underflow.
    """
    values = []
    weights = []
    grids = []
    for b in engine.bases:
        x, w = roots_genlaguerre(nodes or max(2 * b.n, 12), b.k - 1)
        v = b.s * x
        values.append(b.values(v))
        weights.append(w * np.exp(-gammaln(b.k)))
        grids.append(v)
    v1, v2 = np.meshgrid(*grids, indexing="ij")
    states = np.column_stack([v1.ravel(), v2.ravel()])
    ll = np.asarray(log_likelihood(states), float)
    if ll.shape != (len(states),) or np.any(np.isnan(ll)) or np.any(np.isposinf(ll)):
        raise ValueError("Invalid quote log likelihood")
    shift = float(np.max(ll))
    if not np.isfinite(shift):
        raise ValueError("Zero quote likelihood on quadrature grid")
    f = np.exp(ll - shift).reshape(v1.shape)
    L1, L2 = values
    W = np.outer(*weights) * f
    A = np.einsum("ia,ka,jb,lb,ab->ijkl", L1, L1, L2, L2, W, optimize=True).reshape(
        engine.variance_size, engine.variance_size, order="F"
    )
    return A, shift


def _moments(engine, p):
    a, b = engine.bases
    out = []
    cov = []
    for q in p:
        X = q.reshape(engine.variance_shape, order="F")
        e = np.array([a.s * (a.J[:, 0] @ X[:, 0]), b.s * (X[0, :] @ b.J[:, 0])])
        # Exact degree-two projection; requires n>=3, or n=2 cannot represent squares.
        if min(engine.variance_shape) >= 3:
            v11 = a.s**2 * ((a.J @ a.J)[:, 0] @ X[:, 0])
            v22 = b.s**2 * (X[0, :] @ (b.J @ b.J)[:, 0])
            v12 = a.s * b.s * (a.J[:, 0] @ X @ b.J[:, 0])
            C = np.array([[v11, v12], [v12, v22]]) - np.outer(e, e)
        else:
            C = np.full((2, 2), np.nan)
        out.append(e)
        cov.append(C)
    return np.array(out), np.array(cov)


def _triple_products(engine):
    """Moments of posterior times backward likelihood, via exact polynomial triple products."""
    T = []
    for base in engine.bases:
        x, w = roots_genlaguerre(max(base.n, (3 * base.n - 1) // 2), base.k - 1)
        L = base.values(base.s * x)
        T.append(
            np.einsum(
                "ia,ja,ka,a->ijk", L, L, L, w * np.exp(-gammaln(base.k)), optimize=True
            )
        )
    return T


def _multiply_coeff(shape, T, p, b):
    x = p.reshape(shape, order="F")
    y = b.reshape(shape, order="F")
    return np.einsum("ikm,jln,kl,mn->ij", T[0], T[1], x, y, optimize=True).ravel(
        order="F"
    )


def filter_and_smooth(filter, returns, durations, p0, quote_updates=None):
    """Forward evidence and backward messages on the same finite observation chain.
    quote_updates maps 0-based observation index to (matrix, log_scale) or matrix.
    Smoothed moments use the polynomial projection of the product, not a positive density.
    """
    r = np.asarray(returns, float)
    dt = np.broadcast_to(durations, r.shape)
    p = np.asarray(p0, float).ravel(order="F").copy()
    n = filter.n
    if (
        min(filter.engine.variance_shape) < 3
        or r.ndim != 1
        or not len(r)
        or p.shape != (n,)
        or not np.isfinite(p).all()
        or abs(p[0] - 1) > 1e-8
    ):
        raise ValueError(
            "Smoothing requires >=3 modes, nonempty returns and normalized initial moments"
        )
    hist = [p.copy()]
    observation = filter._observation_plan(r, dt)
    scales = []
    evid = []
    for i, (x, t) in enumerate(zip(r, dt)):
        A = observation(i)
        B = None
        shift = 0.0
        if quote_updates and i in quote_updates:
            q = quote_updates[i]
            B, shift = q if isinstance(q, tuple) else (q, 0.0)
        y = filter.observation_action(x, t, p) if A is None else A.T @ p
        if B is not None:
            y = B.T @ y
        z = float(y[0])
        if not np.isfinite(z) or z <= 0:
            raise ValueError(f"Nonpositive joint spectral evidence at observation {i}")
        p = y / z
        hist.append(p.copy())
        scales.append(z)
        evid.append(np.log(z) + shift)
    beta = np.zeros(n)
    beta[0] = 1.0
    smooth = [None] * len(hist)
    smooth[-1] = hist[-1].copy()
    triples = _triple_products(filter.engine)
    for i in range(len(r) - 1, -1, -1):
        A = observation(i)
        if quote_updates and i in quote_updates:
            q = quote_updates[i]
            beta = (q[0] if isinstance(q, tuple) else q) @ beta
        beta = (
            filter.observation_action(r[i], dt[i], beta, False)
            if A is None
            else A @ beta
        ) / scales[i]
        q = _multiply_coeff(filter.engine.variance_shape, triples, hist[i], beta)
        z = q[0]
        if not np.isfinite(z) or z <= 0:
            raise ValueError("Invalid smoothed evidence")
        smooth[i] = q / z
    hist = np.array(hist)
    smooth = np.array(smooth)
    fm, fc = _moments(filter.engine, hist)
    sm, sc = _moments(filter.engine, smooth)
    minimum = float(min(np.linalg.eigvalsh(fc).min(), np.linalg.eigvalsh(sc).min()))
    return SpectralHistory(
        float(sum(evid)),
        hist,
        smooth,
        fm,
        sm,
        fc,
        sc,
        np.array(evid),
        minimum,
        "SIGNED_MOMENTS_WARNING"
        if minimum < -1e-9 or np.any(fm < 0) or np.any(sm < 0)
        else "FINITE_SPECTRAL_MOMENTS_NOT_POSITIVITY_CERTIFIED",
    )
