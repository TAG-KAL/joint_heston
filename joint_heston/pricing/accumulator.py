"""Kink-split direct Laguerre accumulator insertions.
Only log-price and accrued payoff coordinates are coupled by the fixing;
variance polynomials are not unnecessarily evaluated and reprojected.
"""

import itertools

import numpy as np
from scipy.special import roots_legendre

from .realspace import BoundedState


def log_values(log, x):
    x = np.asarray(x, float)
    f = (
        np.sqrt(log.scale)
        * np.exp(-log.scale * np.abs(x) / 2)
        * log.polys(log.scale * np.abs(x))
    )
    return log.T.T @ np.vstack([f * (x >= 0), f * (x < 0)])


def split_rule(lo, hi, breaks, n, max_panel=None):
    if hi <= lo:
        return np.empty(0), np.empty(0)
    g, w = roots_legendre(n)
    e = np.unique(np.r_[lo, [b for b in breaks if lo < b < hi], hi])
    if max_panel is not None:
        e = np.unique(
            np.concatenate(
                [
                    np.linspace(a, b, int(np.ceil((b - a) / max_panel)) + 1)
                    for a, b in itertools.pairwise(e)
                ]
            )
        )
    a, b = e[:-1], e[1:]
    return ((a + b)[:, None] / 2 + (b - a)[:, None] * g / 2).ravel(), (
        (b - a)[:, None] * w / 2
    ).ravel()


def asian_insert(s, states, grid, weight, event_nodes=24):
    """Project each piecewise-linear accumulator insertion in log moneyness.
    Integrate across the exact knot locations log((a_j-a_i)/w), including x=0.
    Identity and zero-weight insertions are exact, including finite coefficients.
    """
    if weight == 0:
        return list(states)
    if weight < 0 or event_nodes < 4:
        raise ValueError("Invalid fixing or event quadrature")
    C = np.array([st.coefficients for st in states])
    left = np.array([st.left for st in states])
    right = np.array([st.right for st in states])
    N = len(grid)
    out = []
    for i, a in enumerate(grid):
        if i == N - 1:
            out.append(states[i])
            continue
        breaks = np.r_[0.0, np.log((grid[i + 1 :] - a) / weight)]
        x, w = split_rule(
            -s.extent, s.extent, breaks, event_nodes, max_panel=8 / s.log.scale
        )
        L = log_values(s.log, x)
        target = np.minimum(a + weight * np.exp(x), grid[-1])
        j = np.minimum(np.searchsorted(grid, target, side="right") - 1, N - 2)
        f = (target - grid[j]) / (grid[j + 1] - grid[j])
        H0 = np.einsum("ijk,kq->ijq", C[i], L, optimize=True)
        H = (1 - f) * np.einsum("qijk,kq->ijq", C[j], L, optimize=True) + f * np.einsum(
            "qijk,kq->ijq", C[j + 1], L, optimize=True
        )
        # The post-fixing right tail is the capped accrued state.
        newleft = left[i]
        newright = right[-1]
        ac = (
            (1 - f) * s.anchor(x, left[j], right[j])
            + f * s.anchor(x, left[j + 1], right[j + 1])
            - s.anchor(x, newleft, newright)
        )
        coef = (
            C[i]
            + np.einsum("kq,ijq,q->ijk", L, H - H0, w, optimize=True)
            + s.generator.one[:, :, None] * (L @ (w * ac))
        )
        out.append(BoundedState(coef, newleft, newright))
    return out


def variance_insertion_weights(log, grid, nodes=24):
    """Exact support of bounded put insertions: beyond sqrt(cap-a), payoff is zero.
    W[i,j,k]= integral phi_k(-r) hat_j(a_i+r^2) dr, j excludes cap.
    Split the integral at every hat-function kink; no arbitrary return-tail cutoff.
    """
    N = len(grid)
    W = np.zeros((N, N, log.dim))
    for i, a in enumerate(grid[:-1]):
        edges = np.sqrt(grid[i:] - a)
        r, w = split_rule(-edges[-1], edges[-1], np.r_[-edges, edges], nodes)
        L = log_values(log, -r)
        target = np.minimum(a + r * r, grid[-1])
        j = np.minimum(np.searchsorted(grid, target, side="right") - 1, N - 2)
        f = (target - grid[j]) / (grid[j + 1] - grid[j])
        np.add.at(W[i], j, (L * (w * (1 - f))).T)
        np.add.at(W[i], j + 1, (L * (w * f)).T)
    W[:, -1] = 0.0  # continuation at cap is identically zero
    return W


def last_two_fixings(s, grid, w1, w2, dt, payment_gap, event_nodes=24):
    """Eliminate final accumulator and interpolation exactly at the penultimate
    fixing: remaining-strike European put, using a single normalized payoff
    propagation. Only the changed log-moneyness evaluation is projected.
    Both positive fixing weights are required. Values normalized by original K.
    """
    if w1 <= 0 or w2 <= 0 or dt < 0 or payment_gap < 0:
        raise ValueError("Invalid final fixing pair")
    put = lambda x: -np.expm1(np.minimum(x, 0.0))
    base = s.propagate(s.terminal(put, 1.0, 0.0), dt)
    return last_two_from_base(s, base, grid, w1, w2, payment_gap, event_nodes)


def last_two_from_base(s, base, grid, w1, w2, payment_gap, event_nodes=24):
    """Linear final-pair insertion, reusable on every Taylor coefficient."""
    disc = np.exp(-s.generator.discount * payment_gap)
    out = []
    for a in grid:
        if a >= 1:
            out.append(BoundedState(np.zeros(s.generator.G.shape), 0.0, 0.0))
            continue
        cutoff = np.log((1 - a) / w1)
        at_money = np.log((1 - a) / (w1 + w2))
        x, w = split_rule(
            -s.extent,
            s.extent,
            [0.0, cutoff, at_money],
            event_nodes,
            max_panel=8 / s.log.scale,
        )
        L = log_values(s.log, x)
        rem = np.maximum(1 - a - w1 * np.exp(x), 0.0)
        ok = rem > 0
        H = np.zeros(s.generator.G.shape[:2] + (len(x),))
        if np.any(ok):
            y = x[ok] + np.log(w2) - np.log(rem[ok])
            Ly = log_values(s.log, y)
            H[:, :, ok] = rem[ok] * (
                np.einsum("ijk,kq->ijq", base.coefficients, Ly, optimize=True)
                + s.generator.one[:, :, None] * s.anchor(y, base.left, base.right)
            )
        left = disc * (1 - a) * base.left
        H *= disc
        H -= s.generator.one[:, :, None] * s.anchor(x, left, 0.0)
        coef = np.einsum("kq,ijq,q->ijk", L, H, w, optimize=True)
        out.append(BoundedState(coef, left, 0.0))
    return out
