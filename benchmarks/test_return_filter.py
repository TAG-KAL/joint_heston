"""Return filtering: observation accuracy and full-history likelihood cost.

The first filter step from the basis gamma prior has an exact density for
decoupled regimes (validation.reference.affine.gamma_prior_density). Each
case evaluates it at returns from -4 to +4 standard deviations and records
the worst relative error. The error therefore includes both the log-space
treatment (log-Laguerre kernel or Fourier inversion) and the variance-basis
truncation.

The year-of-returns case runs a 252-day history and compares the
log-likelihood with a high-resolution Fourier self-reference.
"""

from functools import cache

import numpy as np
import pytest

from joint_heston import DirectReturnFilter, Engine
from validation.scenarios import get

from .references import DECOUPLED, first_step_density, return_grid

DURATIONS = {"daily": 1 / 252, "weekly": 5 / 252, "monthly": 21 / 252}

METHODS = {
    # Library defaults: log-Laguerre kernel at the default log scale.
    "laguerre_default": {},
    # Log-Laguerre with 48 modes and a scale matched to the horizon:
    # c = 60 at one day, shrinking like 1/sqrt(tau) with the return width.
    "laguerre_fine": {"log_modes": 48},
    # Exact-in-log Fourier observation operator (V.3.1).
    "fourier": {"observation_method": "fourier"},
}


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("duration", list(DURATIONS))
@pytest.mark.parametrize("name", DECOUPLED)
def test_first_step_density(run, name, duration, method, n):
    s = get(name)
    tau = DURATIONS[duration]
    settings = dict(METHODS[method])
    if method == "laguerre_fine":
        settings["log_scale"] = float(60.0 * np.sqrt(1 / 252 / tau))
        if duration == "monthly" and n == 8:
            # Size 6080: the contour fails its tail/refinement checks and
            # the Taylor fallback takes about 150 s (2026-11-28).
            pytest.xfail("contour checks fail; Taylor fallback ~150 s")
    engine = Engine(s.params, n)
    shape = tuple(b.k for b in engine.bases)
    scale = tuple(b.s for b in engine.bases)
    exact = first_step_density(name, tau, shape, scale)
    returns = return_grid(name, tau)

    def densities(f):
        return np.array([f.observation(r, tau)[0, 0] for r in returns])

    run(
        densities,
        setup=lambda: DirectReturnFilter(Engine(s.params, n), **settings),
        accuracy=lambda d: {"relative_error": np.abs(d / exact - 1).max()},
        rounds=2,
        scenario=name,
        duration=duration,
        method=method,
        n=n,
    )


def _year(name, seed=7):
    """252 daily returns with the regime's typical daily scale (synthetic)."""
    s = get(name)
    P = s.params
    sd = np.sqrt(sum(f.theta_p for f in P.factors) / 252)
    return np.random.default_rng(seed).standard_normal(252) * sd


@cache
def _year_reference(name):
    s = get(name)
    f = DirectReturnFilter(Engine(s.params, 12), observation_method="fourier")
    return f.run(_year(name), 1 / 252, np.eye(f.n)[0])[1]


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("name", ["benchmark_decoupled", "benchmark"])
def test_year_of_daily_returns(run, name, method):
    s = get(name)
    returns = _year(name)

    def loglik(f):
        return f.run(returns, 1 / 252, np.eye(f.n)[0])[1]

    run(
        loglik,
        setup=lambda: DirectReturnFilter(
            Engine(s.params, 6),
            **{
                **METHODS[method],
                **({"log_scale": 60.0} if method == "laguerre_fine" else {}),
            },
        ),
        accuracy=lambda ll: {"self_converged_error": abs(ll - _year_reference(name))},
        rounds=1,
        scenario=name,
        method=method,
        observations=len(returns),
    )
