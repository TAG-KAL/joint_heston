"""Error measurements against the independent references.

``validation.generate`` and the tests both call these functions, so a stored
budget and the value later checked against it are computed the same way.
"""

from functools import lru_cache

import numpy as np

from joint_heston import Arguments, DirectEuropean, Engine
from joint_heston.contracts.options import Option
from joint_heston.pricing.options import OptionPricer

from .reference import closed_form_transform, european
from .scenarios import get

# Error floor: below this a difference is roundoff, not discretisation.
FLOOR = 1e-12

TRANSFORM_GRID = {
    "scenarios": ("benchmark_decoupled", "low_feller", "high_vol_of_vol", "big_jumps"),
    "maturities": (0.04, 0.5),
    "frequencies": (2.0, 8.0, 20.0),
    "cutoffs": (6, 10),
    "methods": ("full", "triangular"),
    "measures": ("Q", "P"),
}

PRICE_GRID = {
    "scenarios": ("benchmark_decoupled", "low_feller", "high_vol_of_vol", "big_jumps"),
    "maturity": 0.15,
    "settings": ((6, 24),),  # (variance cutoff, log modes)
}


@lru_cache(maxsize=32)
def engine(name, n, decoupled=True):
    s = get(name)
    return Engine(s.decoupled if decoupled else s.params, n)


def transform_error(name, n, method, measure, tau, u):
    s = get(name)
    omega = 1 if measure == "Q" else 0
    value = (
        engine(name, n)
        .evaluate(Arguments(z=1j * u, omega=omega), tau, s.variance, method)
        .value
    )
    ref = closed_form_transform(s.decoupled, 1j * u, tau, s.variance, measure)
    return float(abs(value - ref))


def transform_key(name, n, method, measure, tau, u):
    return f"transform/{name}/n{n}/{method}/{measure}/tau{tau}/u{u}"


def transform_cases():
    g = TRANSFORM_GRID
    for name in g["scenarios"]:
        for n in g["cutoffs"]:
            for method in g["methods"]:
                for measure in g["measures"]:
                    if measure == "P" and method != "full":
                        continue
                    for tau in g["maturities"]:
                        for u in g["frequencies"]:
                            yield name, n, method, measure, tau, u


@lru_cache(maxsize=16)
def direct_pricer(name, n, modes):
    return DirectEuropean(
        engine(name, n), log_modes=modes, log_scale=6, jump_nodes=64, source_nodes=128
    )


def direct_price_errors(name, n, modes, tau):
    """Signed put errors of DirectEuropean on the scenario's strike grid."""
    s = get(name)
    pricer = direct_pricer(name, n, modes)
    return np.array(
        [
            pricer.price(s.spot, K, tau, s.variance, kind="put").value
            - european(s.decoupled, s.spot, K, tau, s.variance, "put")
            for K in s.strikes
        ]
    )


def direct_key(name, n, modes, tau):
    return f"direct_put/{name}/n{n}/M{modes}/tau{tau}"


def option_pricer_errors(name, n, modes, tau):
    """Call and put errors of the real-space OptionPricer, plus its parity residual."""
    s = get(name)
    pricer = OptionPricer(engine(name, n), log_modes=modes, jump_nodes=64)
    out = {"call": [], "put": [], "parity": []}
    for K in s.strikes:
        c = float(pricer.price(Option(K, tau, "call"), s.spot, s.variance))
        p = float(pricer.price(Option(K, tau, "put"), s.spot, s.variance))
        P = s.decoupled
        out["call"].append(c - european(P, s.spot, K, tau, s.variance, "call"))
        out["put"].append(p - european(P, s.spot, K, tau, s.variance, "put"))
        out["parity"].append(
            c - p - s.spot * np.exp(-P.q * tau) + K * np.exp(-P.r * tau)
        )
    return {k: np.array(v) for k, v in out.items()}


def option_key(name, n, modes, tau):
    return f"option_pricer/{name}/n{n}/M{modes}/tau{tau}"
