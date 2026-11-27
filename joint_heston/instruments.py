"""Initial finite-horizon contract adapters; not a complete Volume D implementation."""

import numpy as np
from scipy.special import roots_legendre

from .differentiation import argument_tangents
from .model import Arguments, state


def forward(P, S, tau):
    return S * np.exp((P.r - P.q) * tau)


def european(
    engine, S, K, tau, v, kind="call", cutoff=120, nodes=96, method="triangular"
):
    """Two-probability Fourier formula with explicit finite cutoff; caller refines cutoff/nodes/N."""
    if (
        min(S, K) <= 0
        or tau < 0
        or kind not in ("call", "put")
        or cutoff <= 0
        or nodes < 1
    ):
        raise ValueError("Invalid option inputs")
    if tau == 0:
        return max(S - K, 0) if kind == "call" else max(K - S, 0)
    P = engine.params
    k = np.log(K / S)
    u, w = roots_legendre(nodes)
    u = (u + 1) * cutoff / 2
    w = w * cutoff / 2
    norm = np.exp((P.r - P.q) * tau)
    vals = np.zeros(2)
    for x, weight in zip(u, w):
        f0 = engine.evaluate(Arguments(z=1j * x, omega=1), tau, v, method).value
        f1 = (
            engine.evaluate(Arguments(z=1 + 1j * x, omega=1), tau, v, method).value
            / norm
        )
        vals += weight * np.real(np.exp(-1j * x * k) * np.array([f0, f1]) / (1j * x))
    p0, p1 = 0.5 + vals / np.pi
    call = S * np.exp(-P.q * tau) * p1 - K * np.exp(-P.r * tau) * p0
    return float(
        call
        if kind == "call"
        else call - S * np.exp(-P.q * tau) + K * np.exp(-P.r * tau)
    )


def perp_price(S, v, basis):
    z0, z1, z2 = basis
    return S * np.exp(z0 + np.dot([z1, z2], state(v)))


def implied_funding(P, basis):
    """Local Q drift matching for continuous F-notional funding; not a contract anchor."""
    z = np.asarray(basis[1:], float)
    sig = P.arr("sigma")
    f0 = P.r - P.q + z @ P.arr("beta")
    f = z * (P.arr("eta") - P.arr("kappa_q")) + 0.5 * sig**2 * z * z
    fc = z[0] * P.c21 * sig[0] + z[1] * P.c12 * sig[1] + P.b * sig.prod() * z.prod()
    return np.r_[f0, f, fc]


def variance_swap(engine, tau, v, measure="Q"):
    if tau <= 0 or measure not in ("P", "Q"):
        raise ValueError("Invalid variance contract")
    P = engine.params
    w = int(measure == "Q")
    A = Arguments(omega=w)
    vv = state(v)
    kp = P.arr("kappa_q" if w else "kappa_p")
    th = P.arr("beta") / kp
    integ = th * tau + (vv - th) * (-np.expm1(-kp * tau)) / kp
    cross = (
        argument_tangents(engine, A, tau, v, "gamma_cross", 1)[1].real
        if P.a != 0
        else 0.0
    )
    jumps = (
        P.lambda_q * (P.sigma_j**2 + P.mu_j_q**2) if w else P.lambda_p * P.sigma_j**2
    )
    return float((integ.sum() + 2 * P.a * cross) / tau + jumps)
