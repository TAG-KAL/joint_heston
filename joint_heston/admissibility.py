"""C.11: sufficient continuum moment certificates, not exact general moment domains."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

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
    """First real positive explosion time of scalar autonomous Riccati; a>0."""
    disc = b * b - 4 * a * c
    if disc >= 0:
        # stable larger root; equilibrium or any initial point below upper root cannot explode upward
        upper = (-b + np.sqrt(disc)) / (2 * a)
        if p <= upper:
            return np.inf
    # if no real roots or starting above upper root, integrate positive reciprocal
    if p < 0:
        val = quad(lambda x: 1 / (a * x * x + b * x + c), p, 0, epsabs=1e-11)[0]
        return (
            val
            + quad(lambda x: 1 / (a * x * x + b * x + c), 0, np.inf, epsabs=1e-11)[0]
        )
    return quad(lambda x: 1 / (a * x * x + b * x + c), p, np.inf, epsabs=1e-11)[0]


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
