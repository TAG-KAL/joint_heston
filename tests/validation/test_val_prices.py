"""European prices against the Fourier reference (decoupled) and Monte Carlo (correlated)."""

import itertools
import json

import numpy as np
import pytest
from budget import check

from joint_heston import DirectEuropean, Engine
from validation import measure
from validation.generate import MC
from validation.scenarios import get

G = measure.PRICE_GRID


@pytest.mark.parametrize("name", G["scenarios"])
@pytest.mark.parametrize("setting", G["settings"], ids=lambda x: f"n{x[0]}M{x[1]}")
def test_direct_european_within_budget(name, setting):
    n, modes = setting
    err = measure.direct_price_errors(name, n, modes, G["maturity"])
    check(measure.direct_key(name, n, modes, G["maturity"]), float(np.abs(err).max()))


def test_option_pricer_within_budget():
    key = measure.option_key("benchmark_decoupled", 6, 24, G["maturity"])
    errs = measure.option_pricer_errors("benchmark_decoupled", 6, 24, G["maturity"])
    for kind, e in errs.items():
        check(f"{key}/{kind}", float(np.abs(e).max()))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["benchmark_decoupled", "low_feller", "big_jumps"])
def test_direct_european_converges_to_fourier(name):
    ladder = ((6, 24), (8, 40), (10, 56), (12, 64))
    worst = [
        float(np.abs(measure.direct_price_errors(name, n, m, 0.15)).max())
        for n, m in ladder
    ]
    assert all(b <= 1.5 * a for a, b in itertools.pairwise(worst)), worst
    assert worst[-1] < worst[0] / 4, f"refinement barely helps: {worst}"


def _mc_cases():
    if not MC.exists():
        return []
    return list(json.loads(MC.read_text())["cases"].items())


@pytest.mark.slow
@pytest.mark.parametrize("case", _mc_cases(), ids=lambda c: c[0])
def test_correlated_prices_agree_with_monte_carlo(case):
    """|library - MC| <= 4 SE + MC time-step bias + library refinement change."""
    name, ref = case
    s = get(name)
    tau = ref["maturity"]
    lo = DirectEuropean(
        Engine(s.params, 8), log_modes=40, log_scale=6, jump_nodes=64, source_nodes=128
    )
    hi = DirectEuropean(
        Engine(s.params, 10), log_modes=56, log_scale=6, jump_nodes=64, source_nodes=128
    )
    for K, mc, se, bias in zip(
        ref["strikes"], ref["price"], ref["stderr"], ref["bias"]
    ):
        p_lo = lo.price(s.spot, K, tau, s.variance, "put").value
        p_hi = hi.price(s.spot, K, tau, s.variance, "put").value
        allowed = 4 * se + bias + abs(p_hi - p_lo)
        assert abs(p_hi - mc) <= allowed, (
            f"{name} K={K}: lib {p_hi:.6f} mc {mc:.6f} diff {p_hi - mc:.2e} > {allowed:.2e}"
        )
