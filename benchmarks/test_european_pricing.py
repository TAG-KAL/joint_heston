"""European calls and puts across regimes, maturities and strikes.

Strikes sit at fixed standardized log-moneyness (-2..2 sd), so short and long
maturities are comparable. Each case prices five calls and five puts with a
fresh pricer at its default settings (what a user gets) and records the worst
absolute error per kind against the exact Lewis-Fourier price.
"""

from functools import cache

import numpy as np
import pytest

from joint_heston import DirectEuropean, Engine
from joint_heston.contracts.options import Option
from joint_heston.pricing.options import OptionPricer
from validation.scenarios import get

from .references import CORRELATED, DECOUPLED, MATURITIES, european_prices, strikes

N = 8


def _price_all(pricer_kind, pricer, s, tau, Ks):
    out = {}
    for kind in ("call", "put"):
        if pricer_kind == "direct":
            out[kind] = np.array(
                [pricer.price(s.spot, K, tau, s.variance, kind).value for K in Ks]
            )
        else:
            out[kind] = np.array(
                [
                    float(pricer.price(Option(K, tau, kind), s.spot, s.variance))
                    for K in Ks
                ]
            )
    return out


def _build(pricer_kind, params, n=N, **settings):
    engine = Engine(params, n)
    if pricer_kind == "direct":
        return DirectEuropean(engine, **settings)
    return OptionPricer(engine, **settings)


@pytest.mark.parametrize("tau", MATURITIES, ids=lambda t: f"T{t:.3g}")
@pytest.mark.parametrize("pricer_kind", ["direct", "option"])
@pytest.mark.parametrize("name", DECOUPLED)
def test_decoupled_surface(run, name, pricer_kind, tau):
    s = get(name)
    Ks = strikes(name, tau)
    exact = {k: european_prices(name, tau, k) for k in ("call", "put")}
    run(
        lambda p: _price_all(pricer_kind, p, s, tau, Ks),
        setup=lambda: _build(pricer_kind, s.params),
        accuracy=lambda v: {
            "call_error": np.abs(v["call"] - exact["call"]).max(),
            "put_error": np.abs(v["put"] - exact["put"]).max(),
        },
        rounds=2,
        scenario=name,
        pricer=pricer_kind,
        maturity=tau,
        n=N,
        options=2 * len(Ks),
    )


@cache
def _self_reference(name, tau):
    s = get(name)
    fine = _build("option", s.params, n=16, log_modes=40)
    return _price_all("option", fine, s, tau, strikes(name, tau))


@pytest.mark.parametrize("tau", (0.25, 1.0), ids=lambda t: f"T{t:.3g}")
@pytest.mark.parametrize("pricer_kind", ["direct", "option"])
@pytest.mark.parametrize("name", CORRELATED)
def test_correlated_surface(run, name, pricer_kind, tau):
    """Correlated regimes: against an n=16, M=40 self-reference."""
    s = get(name)
    Ks = strikes(name, tau)
    ref = _self_reference(name, tau)
    run(
        lambda p: _price_all(pricer_kind, p, s, tau, Ks),
        setup=lambda: _build(pricer_kind, s.params),
        accuracy=lambda v: {
            "self_converged_error": max(
                np.abs(v[k] - ref[k]).max() for k in ("call", "put")
            )
        },
        rounds=2,
        scenario=name,
        pricer=pricer_kind,
        maturity=tau,
        n=N,
    )
