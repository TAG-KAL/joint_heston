"""Cached independent references for the work-precision benchmarks.

Exact references exist for decoupled regimes (a = b = c12 = c21 = 0): the
affine closed form, Lewis-Fourier European prices, the exact variance swap and
the exact first-step return density under a gamma prior. Correlated regimes
and path contracts use a high-resolution self-reference; benchmarks label
that error ``self_converged_error`` so the two kinds are never mixed.
"""

from functools import cache

import numpy as np

from joint_heston.differentiation.structural import from_natural, natural_vector
from validation.reference.affine import closed_form_transform, gamma_prior_density
from validation.reference.fourier import european
from validation.scenarios import get

DECOUPLED = ("benchmark_decoupled", "low_feller", "high_vol_of_vol", "big_jumps")
CORRELATED = ("benchmark", "strong_cross")
MATURITIES = (1 / 52, 0.25, 1.0, 3.0)
MONEYNESS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def total_variance(s, tau):
    """Rough Q return variance over tau, used only to place strikes and returns."""
    P = s.params
    theta = sum(f.kappa_p * f.theta_p / f.kappa_q for f in P.factors)
    return tau * (theta + P.lambda_q * (P.mu_j_q**2 + P.sigma_j**2))


def strikes(name, tau):
    """Strikes at fixed standardized log-moneyness, so every maturity is comparable."""
    s = get(name)
    sd = np.sqrt(total_variance(s, tau))
    return tuple(float(s.spot * np.exp(m * sd)) for m in MONEYNESS)


@cache
def european_prices(name, tau, kind):
    s = get(name)
    return np.array(
        [
            european(s.params, s.spot, K, tau, s.variance, kind)
            for K in strikes(name, tau)
        ]
    )


@cache
def transform(name, tau, frequencies, measure="Q"):
    s = get(name)
    z = 1j * np.asarray(frequencies, float)
    return closed_form_transform(s.params, z, tau, s.variance, measure)


def variance_swap(name, tau):
    """Exact annualized fair variance for a decoupled regime under Q."""
    s = get(name)
    P = s.params
    v = np.asarray(s.variance)
    kq = np.array([f.kappa_q for f in P.factors])
    theta = np.array([f.kappa_p * f.theta_p for f in P.factors]) / kq
    diffusion = np.sum(theta * tau + (v - theta) * (-np.expm1(-kq * tau)) / kq)
    jumps = P.lambda_q * (P.mu_j_q**2 + P.sigma_j**2) * tau
    return (diffusion + jumps) / tau


@cache
def spot_greeks(name, tau, K, kind, h=1e-2):
    """Delta and gamma of the exact price by central differences in spot.

    The Lewis price is accurate to about 1e-13, so the difference noise is
    about 1e-11 for gamma; the truncation error is O(h^2) and below that.
    """
    s = get(name)
    price = lambda S: european(s.params, S, K, tau, s.variance, kind)
    up, mid, down = price(s.spot + h), price(s.spot), price(s.spot - h)
    return {
        "value": mid,
        "delta": (up - down) / (2 * h),
        "gamma": (up - 2 * mid + down) / (h * h),
    }


@cache
def structural_derivative(name, tau, K, kind, index, h=1e-5):
    """Exact price derivative along one natural coordinate (central difference)."""
    s = get(name)
    x = natural_vector(s.params)
    e = np.eye(19)[index]

    def price(P):
        return european(P, s.spot, K, tau, s.variance, kind)

    return (
        price(from_natural(s.params, x + h * e))
        - price(from_natural(s.params, x - h * e))
    ) / (2 * h)


def return_grid(name, tau, quantiles=(-4.0, -2.0, -1.0, -0.25, 0.25, 1.0, 2.0, 4.0)):
    """Returns at fixed standardized quantiles (zero excluded: see gamma_prior_density)."""
    s = get(name)
    P = s.params
    sd = np.sqrt(tau * (sum(f.theta_p for f in P.factors) + P.lambda_p * P.sigma_j**2))
    return tuple(float(q * sd) for q in quantiles)


@cache
def first_step_density(name, tau, shape, scale):
    """Exact first filter step: return density under the basis gamma prior."""
    s = get(name)
    return np.array(
        [
            gamma_prior_density(s.params, r, tau, shape, scale)
            for r in return_grid(name, tau)
        ]
    )
