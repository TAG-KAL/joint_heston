"""C.11 sufficient continuum stability and tail diagnostics, not convergence proof."""

import numpy as np

from ..model import Arguments


def inverse_potential_limit(P):
    k = P.arr("k").sum()
    c = 1 + max(P.b, 0)
    return (k - c) ** 2 / (8 * c) if k > c else 0.0


def radial_fourier_bound(P, u, t, v, measure="P", stock_weighted=False):
    """Upper bound for endpoint or Q share-measure CF modulus. Conditional.
    The scalar expression uses branch-safe real Riccati evaluation; large values
    use a stable asymptotic form for the hyperbolic ratio.
    """
    if t < 0 or measure not in ("P", "Q") or stock_weighted and measure != "Q":
        raise ValueError("Invalid bound controls")
    C = P.C
    wi = [0, 2]
    vi = [1, 3]
    Cperp = C[np.ix_(wi, wi)] - C[np.ix_(wi, vi)] @ np.linalg.solve(
        C[np.ix_(vi, vi)], C[np.ix_(vi, wi)]
    )
    sig = P.arr("sigma")
    delta = np.linalg.eigvalsh(Cperp)[0] * min(sig**2)
    cp = 1 + max(P.b, 0)
    lam = 0.5 * delta * u * u
    k = P.arr("k").sum()
    B = -np.diag(P.arr("kappa_p" if measure == "P" else "kappa_q"))
    if stock_weighted:
        B += np.diag(P.arr("eta")) + np.array(
            [
                [0, (P.c21 * sig[1] + P.c12 * sig[0]) / 2],
                [(P.c21 * sig[1] + P.c12 * sig[0]) / 2, 0],
            ]
        )
    K = max(0, -np.linalg.eigvalsh(B)[0])
    disc = np.sqrt(K * K + 2 * cp * lam)
    if lam == 0 or t == 0:
        return 1.0
    # d'=lam-K*d-cp*d^2/2; use stable exp(-disc*t) ratio
    e = np.exp(-disc * t)
    den = (disc + K) + (disc - K) * e
    d = 2 * lam * (-np.expm1(-disc * t)) / den
    logY = (disc - K) * t / 2 + np.log(den / (2 * disc))
    integral = 2 * logY / cp
    return float(np.exp(-d * np.sum(np.asarray(v) / sig**2) - k * integral / 2))


def energy_bound(P, measure="P", characteristic=True):
    """Restricted cutoff-independent product-gamma logarithmic norm bound.
    Measure-specific marginal scales required. Returns None if inconclusive.
    """
    if measure not in ("P", "Q"):
        raise ValueError("Unknown measure")
    k = P.arr("k")
    s = P.arr("alpha") / P.arr("kappa_p" if measure == "P" else "kappa_q")
    alpha = P.arr("alpha")
    if np.any(k <= 1):
        return None
    C = 4 * (k - 0.5) ** 2 / (s * (k - 1)) + 4 * k / s
    D = 8 * (k - 0.5) ** 2 / (k - 1) ** 2 + 8
    rho = np.linalg.eigvalsh(P.C)[0] if characteristic else 1 - abs(P.b)
    d = abs(P.b) * P.arr("sigma").prod()
    if d == 0:
        return 0.0
    low = d * D[1] / (4 * rho * alpha[1])
    high = 4 * rho * alpha[0] / (d * D[0])
    if low > high:
        return None
    x = np.clip(np.sqrt(C[1] / C[0]), low, high)
    return float(d * (x * C[0] + C[1] / x) / 4)


def density_entropies(engine, t, v):
    # Transform jets enforce local domain certificate; exact first moments may
    # exist without this two-sided sufficient margin, which is then unclassified.
    vals = []
    for w in (0, 1):
        vals.append(
            engine.jet(Arguments(omega=w), t, v, {"omega": 1}).derivatives[(1,)].real
        )
    return {
        "P_to_Q": float(-vals[0]),
        "Q_to_P": float(vals[1]),
        "notes": "Finite conditional entropy estimates; depends on selected full-filtration density convention.",
    }
