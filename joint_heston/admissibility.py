"""C.11: sufficient continuum moment certificates, not exact general moment domains."""

from dataclasses import dataclass

import numpy as np

from .model import coefficients, state


@dataclass(frozen=True)
class Certificate:
    status: str
    reason: str
    horizon: float = np.inf
    inverse_margin: float = np.inf

    @property
    def certified(self):
        return self.status == "CERTIFIED_FINITE"


def boundary(P):
    k = P.arr("k")
    return P.premium == 0 or max(k) >= 1 or k.sum() >= 1 + max(P.b, 0)


def riccati_horizon(a, b, c, p):
    """First real positive explosion time of D' = a D^2 + b D + c, D(0) = p, a > 0.

    C.11.8a / C.11.6k in closed form: tau = int_p^inf dx / (a x^2 + b x + c) when the
    quadratic is positive on [p, inf); otherwise the path meets an equilibrium.
    """
    disc = b * b - 4 * a * c
    eps = 8 * np.finfo(float).eps
    if abs(disc) <= eps * max(b * b, abs(4 * a * c)):
        disc = 0.0  # double root up to rounding
    y = 2 * a * p + b  # positive and larger than sqrt(disc) past the upper root
    if disc >= 0:
        delta = np.sqrt(disc)
        rhs = a * p * p + b * p + c
        # The path stays below the upper equilibrium, decreases towards it, or
        # starts on it up to rounding.
        if y <= delta or rhs <= eps * (a * p * p + abs(b * p) + abs(c)):
            return np.inf
        if delta == 0:
            return 2 / y
        # log((y + delta) / (y - delta)) / delta, with y - delta in cancellation-free form.
        return np.log1p(2 * delta * (y + delta) / (4 * a * rhs)) / delta
    q = np.sqrt(-disc)
    return 2 * np.arctan2(q, y) / q


def certify(P, A, tau, v):
    v = state(v)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("Invalid maturity")
    if tau == 0:
        return Certificate("CERTIFIED_FINITE", "Zero duration")
    if not boundary(P) or (P.premium != 0 and v.sum() == 0):
        return Certificate(
            "DOMAIN_UNCLASSIFIED",
            "Equivalent-measure boundary condition not established",
        )
    a = A.real()
    z, w = a.z, a.omega
    if 1 - 2 * P.sigma_j**2 * a.xi <= 0:
        return Certificate("PROVEN_DIVERGENT", "Gaussian jump-square moment")
    if (
        z in (0, 1)
        and (z == 0 and 0 <= w <= 1 or z == 1 and w == 1)
        and max(a.p) <= 0
        and a.gamma == (0, 0, 0)
        and a.xi <= 0
    ):
        return Certificate(
            "CERTIFIED_FINITE", "Probability/density/stock endpoint domination"
        )
    if (
        z == 0
        and 0 <= w <= 1
        and max(a.p) <= 0
        and a.xi <= 0
        and a.gamma[0] <= 0
        and a.gamma[1] <= 0
        and (a.gamma[2] <= 0 or a.gamma[2] ** 2 <= 4 * a.gamma[0] * a.gamma[1])
    ):
        return Certificate(
            "CERTIFIED_FINITE",
            "Nonpositive integrated potential and density domination",
        )
    c = coefficients(P, a)
    sig = P.arr("sigma")
    cp = 1 + max(P.b, 0)
    ks = P.arr("k").sum()
    ww = w * (w - 1)
    drift = np.array(
        [
            [c.b[0], z * (P.c21 * sig[1] + P.c12 * sig[0]) / 2],
            [z * (P.c21 * sig[1] + P.c12 * sig[0]) / 2, c.b[1]],
        ],
        float,
    )
    K = np.linalg.eigvalsh(drift)[-1]
    # Inside strip drop full nonpositive density energy, not just its residual.
    if 0 <= w <= 1:
        diag = 0.5 * z * (z - 1) + np.array(a.gamma[:2])
        cross = P.a * z * (z - w) + a.gamma[2]
    else:
        diag = c.c
        cross = c.cross
    Q = np.array(
        [
            [sig[0] ** 2 * diag[0], sig.prod() * cross / 2],
            [sig.prod() * cross / 2, sig[1] ** 2 * diag[1]],
        ],
        float,
    )
    B = max(0, np.linalg.eigvalsh(Q)[-1])
    d0 = max(0, *(sig**2 * np.array(a.p)))
    lam = (
        0
        if ww <= 0 or P.premium == 0
        else ww
        * P.premium**2
        * np.linalg.norm(P.density_matrices[4], 2)
        / (2 * min(sig**2))
    )
    margin = np.inf if lam == 0 else (ks - cp) ** 2 / (8 * cp) - lam
    if lam > 0 and (ks <= cp or margin < 0):
        return Certificate(
            "DOMAIN_UNCLASSIFIED",
            "Inverse-potential sufficient bound fails",
            inverse_margin=margin,
        )
    horizon = riccati_horizon(cp / 2, K, B, d0)
    return Certificate(
        "CERTIFIED_FINITE" if tau < horizon else "DOMAIN_UNCLASSIFIED",
        "Signed radial Riccati envelope",
        horizon,
        margin,
    )
