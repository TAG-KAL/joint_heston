"""Path-dependent and variance contracts through the unified pricing engine.

Variance swaps have an exact decoupled reference. Path contracts are compared
with a higher-resolution self-reference (n=10, 32 log modes) and report
``self_converged_error``. A contract that cannot be priced at the default
resolution is recorded as a failure rather than skipped.
"""

from functools import cache

import pytest

from joint_heston import (
    American,
    ArithmeticAsian,
    Barrier,
    ContinuousBarrier,
    DiscreteLookback,
    Engine,
    PricingEngine,
    VarianceSwap,
)
from joint_heston.contracts.options import Option
from validation.scenarios import get

from .references import DECOUPLED, variance_swap

FIXINGS = (0.05, 0.1, 0.15, 0.2, 0.25)


def contracts():
    return {
        "asian_call": ArithmeticAsian(100.0, FIXINGS, "call"),
        "up_and_out_call": Barrier(Option(100.0, 0.25, "call"), FIXINGS, upper=120.0),
        "double_barrier_call": ContinuousBarrier(
            Option(100.0, 0.1, "call"), lower=90.0, upper=110.0
        ),
        "lookback_call": DiscreteLookback(100.0, FIXINGS, "call"),
        "american_put": American(100.0, 0.25, "put"),
    }


@pytest.mark.parametrize("tau", (0.1, 1.0, 3.0), ids=lambda t: f"T{t:.3g}")
@pytest.mark.parametrize("name", DECOUPLED)
def test_variance_swap(run, name, tau):
    s = get(name)
    exact = variance_swap(name, tau)
    run(
        lambda pe: pe.price(VarianceSwap(tau), s.spot, s.variance, quantity="variance"),
        setup=lambda: PricingEngine(Engine(s.params, 6)),
        accuracy=lambda v: {"relative_error": abs(v / exact - 1)},
        rounds=3,
        scenario=name,
        maturity=tau,
    )


@cache
def _self_reference(name, contract):
    s = get(name)
    fine = PricingEngine(Engine(s.params, 10), log_modes=32)
    return float(fine.price(contracts()[contract], s.spot, s.variance))


SLOW = {"double_barrier_call", "lookback_call"}


@pytest.mark.parametrize("contract", list(contracts()))
@pytest.mark.parametrize("name", ["benchmark_decoupled", "benchmark"])
def test_path_contract(run, name, contract):
    s = get(name)
    c = contracts()[contract]
    run(
        lambda pe: float(pe.price(c, s.spot, s.variance)),
        setup=lambda: PricingEngine(Engine(s.params, 6)),
        accuracy=lambda v: {
            "self_converged_error": abs(v - _self_reference(name, contract))
        },
        rounds=1 if contract in SLOW else 2,
        scenario=name,
        contract=contract,
    )
