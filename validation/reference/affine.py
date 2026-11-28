"""Transforms of the decoupled model, written from the SDEs in C.6.1-C.6.2.

With a = b = c12 = c21 = 0 the model under measure M in {P, Q} is

    dX = [mu_M - (V1 + V2)/2] dt + sqrt(V1) dW1 + sqrt(V2) dW2 + dJ
    dVj = (beta_j - kappa_j^M Vj) dt + sigma_j sqrt(Vj) dBj,  d<Wj,Bj> = rho_j dt

where mu_Q = r - q - chi_Q with Q jumps N(mu_J^Q, sigma_J^2) at rate lambda_Q,
and mu_P = m with P jumps N(0, sigma_J^2) at rate lambda_P. Then

    E^M[exp(z (X_T - X_0) + p.V_T)] = exp(A(tau) + B1 v1 + B2 v2)
    Bj' = alpha_j Bj^2 + (eta_j z - kappa_j^M) Bj + z(z - 1)/2,   Bj(0) = pj
    A'  = sum_j beta_j Bj + jump_exponent(z),                     A(0) = 0.

``ode_transform`` integrates this system; ``closed_form_transform`` uses the
"little trap" Heston solution. Each one checks the other.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class AffineParameters:
    alpha: np.ndarray
    beta: np.ndarray
    kappa: np.ndarray
    eta: np.ndarray
    drift: float
    jump_rate: float
    jump_mean: float
    jump_sd: float


def is_decoupled(P, tol=0.0):
    return max(abs(P.a), abs(P.b), abs(P.c12), abs(P.c21)) <= tol


def affine_parameters(P, measure="Q"):
    if measure not in ("P", "Q"):
        raise ValueError("measure must be 'P' or 'Q'")
    f = (P.factor1, P.factor2)
    sj = P.sigma_j
    if measure == "Q":
        rate, mean = P.lambda_q, P.mu_j_q
        chi = rate * np.expm1(mean + sj * sj / 2)
        drift = P.r - P.q - chi
        kappa = [x.kappa_q for x in f]
    else:
        rate, mean, drift = P.lambda_p, 0.0, P.m
        kappa = [x.kappa_p for x in f]
    return AffineParameters(
        alpha=np.array([x.sigma**2 / 2 for x in f]),
        beta=np.array([x.kappa_p * x.theta_p for x in f]),
        kappa=np.array(kappa, float),
        eta=np.array([x.rho * x.sigma for x in f]),
        drift=float(drift),
        jump_rate=float(rate),
        jump_mean=float(mean),
        jump_sd=float(sj),
    )


def _jump_exponent(a, z):
    return a.drift * z + a.jump_rate * np.expm1(
        a.jump_mean * z + a.jump_sd**2 * z * z / 2
    )


def _require_decoupled(P):
    if not is_decoupled(P):
        raise ValueError("Affine reference needs a = b = c12 = c21 = 0")


def ode_transform(P, z, tau, v, p=(0, 0), measure="Q", rtol=1e-13, atol=1e-15):
    """Integrate the Riccati system (slow; used to validate the closed form)."""
    _require_decoupled(P)
    a = affine_parameters(P, measure)
    z = complex(z)
    b = a.eta * z - a.kappa
    c = z * (z - 1) / 2
    jump = _jump_exponent(a, z)

    def rhs(_, y):
        B = y[0:2] + 1j * y[2:4]
        dB = a.alpha * B * B + b * B + c
        dA = a.beta @ B + jump
        return np.concatenate([dB.real, dB.imag, [dA.real, dA.imag]])

    p = np.asarray(p, complex)
    y0 = np.concatenate([p.real, p.imag, [0.0, 0.0]])
    sol = solve_ivp(rhs, (0.0, tau), y0, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise ArithmeticError(sol.message)
    y = sol.y[:, -1]
    B = y[0:2] + 1j * y[2:4]
    return complex(np.exp(y[4] + 1j * y[5] + B @ np.asarray(v, float)))


def closed_form_transform(P, z, tau, v, measure="Q"):
    """E^M[exp(z (X_T - X_0))], vectorised over z (zero terminal loading).

    Uses the root x_- = (-b - d)/(2 alpha), Re d >= 0, and
    g = x_-/x_+, which avoids the principal-branch logarithm discontinuity.
    """
    _require_decoupled(P)
    a = affine_parameters(P, measure)
    z = np.asarray(z, complex)
    v = np.asarray(v, float)
    zz = z[..., None]
    b = a.eta * zz - a.kappa
    c = zz * (zz - 1) / 2
    d = np.sqrt(b * b - 4 * a.alpha * c)
    d = np.where(d.real < 0, -d, d)
    x_minus = (-b - d) / (2 * a.alpha)
    g = (-b - d) / (-b + d)
    e = np.exp(-d * tau)
    B = x_minus * (1 - e) / (1 - g * e)
    log_ratio = np.log((1 - g * e) / (1 - g))
    A = (a.beta * (x_minus * tau - log_ratio / a.alpha)).sum(-1)
    return np.exp(A + _jump_exponent(a, z) * tau + B @ v)
