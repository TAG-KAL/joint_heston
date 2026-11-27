"""Canonical state and full-filtration density operations, vectorized over states."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _states(v):
    v = np.asarray(v, float)
    if v.shape[-1:] != (2,) or np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("Nonnegative finite two-factor states required")
    return v


def diffusion(P, v):
    u = np.sqrt(_states(v))
    g = np.zeros(u.shape[:-1] + (3, 4))
    g[..., 0, 0] = u[..., 0]
    g[..., 0, 2] = u[..., 1]
    g[..., 1, 1] = P.factor1.sigma * u[..., 0]
    g[..., 2, 3] = P.factor2.sigma * u[..., 1]
    return g


def state_covariance(P, v):
    G = diffusion(P, v)
    return G @ P.C @ np.swapaxes(G, -1, -2)


def drift(P, v, measure="P"):
    v = _states(v)
    if measure not in ("P", "Q"):
        raise ValueError("measure must be P or Q")
    x = (
        P.m - 0.5 * v.sum(-1)
        if measure == "P"
        else P.r - P.q - P.chi_q - 0.5 * v.sum(-1) - P.a * np.sqrt(v.prod(-1))
    )
    return np.concatenate(
        [
            x[..., None],
            P.arr("beta") - v * P.arr("kappa_p" if measure == "P" else "kappa_q"),
        ],
        axis=-1,
    )


def risk_premiums(P, v):
    cross = P.a * np.sqrt(_states(v).prod(-1))
    return {
        "continuous": P.premium,
        "jump": P.chi_p - P.chi_q,
        "correlation": cross,
        "total": P.premium + P.chi_p - P.chi_q + cross,
    }


def loading(P, v):
    v = _states(v)
    u = np.sqrt(v)
    L, E, *_ = P.density_matrices
    h = u @ L.T
    if P.premium != 0:
        if np.any(v.sum(-1) == 0):
            raise ValueError("Singular density at joint origin; do not regularize")
        h = h + P.premium * (u @ E.T) / v.sum(-1)[..., None]
    return h


def jump_log_ratio(P, marks):
    y = np.asarray(marks, float)
    s = P.sigma_j**2
    return np.log(P.lambda_q / P.lambda_p) + P.mu_j_q * y / s - P.mu_j_q**2 / (2 * s)


def log_density_increment(P, v, dB, counts, mark_sum, dt, measure="P"):
    """Left-endpoint approximation of log(dQ/dP) along a P or Q path.
    dB contains actual Brownian increments under the specified measure.
    Aggregated jump counts and sums suffice for this common-variance Gaussian law.
    """
    if measure not in ("P", "Q") or dt < 0:
        raise ValueError("Invalid measure/dt")
    h = loading(P, v)
    flat = h.reshape(-1, 4)
    H = cho_solve(cho_factor(P.C), flat.T).T.reshape(h.shape)
    energy = (h * H).sum(-1)
    s = P.sigma_j**2
    n = np.asarray(counts)
    y = np.asarray(mark_sum)
    return (
        -(H * np.asarray(dB)).sum(-1)
        + (0.5 if measure == "Q" else -0.5) * energy * dt
        - (P.lambda_q - P.lambda_p) * dt
        + n * (np.log(P.lambda_q / P.lambda_p) - P.mu_j_q**2 / (2 * s))
        + P.mu_j_q * y / s
    )
