"""Calibration objective and derivative costs on three panel types.

Panels: a joint panel (returns, an option and a perpetual's funding quoted
concurrently), an option surface only, and returns only. The reference for
each gradient is the finite-difference curvature of the same finite objective
(``curvature(method="difference")``), recorded as ``fd_mismatch``; it is
limited by the difference step (about 1e-6 relative), not by the method.
"""

from functools import cache

import numpy as np
import pytest

from joint_heston import JointCalibration, MarketData, Option, Quote, benchmark

from .workloads import FILTER, FREE, PRICING, V, joint


def _surface():
    quotes = tuple(
        Quote(Option(k, 0.1, "put"), 100, V, max(k - 100, 0) + 2, 1.0)
        for k in range(85, 116, 5)
    )
    return JointCalibration(
        benchmark(), MarketData(quotes=quotes), n=3, pricing_settings=PRICING
    )


def _returns():
    r = np.random.default_rng(5).standard_normal(20) * 0.012
    data = MarketData(returns=tuple(r), durations=tuple([1 / 252] * 20))
    return JointCalibration(benchmark(), data, n=3, filter_settings=FILTER)


PANELS = {"joint": joint, "surface": _surface, "returns": _returns}
FREE3 = FREE[:3]


@cache
def _difference(panel):
    return PANELS[panel]().curvature(free=FREE3, method="difference")


@pytest.mark.parametrize("panel", list(PANELS))
def test_objective(run, panel):
    run(lambda cal: cal.evaluate().loss, setup=PANELS[panel], rounds=3, panel=panel)


@pytest.mark.parametrize("panel", list(PANELS))
def test_analytic_curvature(run, panel):
    """Gradient and Hessian of the finite objective in three free coordinates."""
    ref = _difference(panel)
    run(
        lambda cal: cal.curvature(free=FREE3, method="analytic"),
        setup=PANELS[panel],
        accuracy=lambda c: {
            "fd_mismatch": np.abs(c.gradient - ref.gradient).max()
            / max(np.abs(ref.gradient).max(), 1e-12),
            "hessian_fd_mismatch": np.abs(c.matrix - ref.matrix).max()
            / max(np.abs(ref.matrix).max(), 1e-12),
        },
        rounds=2,
        panel=panel,
    )


@pytest.mark.parametrize("panel", ["joint", "surface"])
def test_contour_adjoint_gradient(run, panel):
    ref = _difference(panel)

    def gradient(cal):
        return np.asarray(cal.contour_adjoint_gradient(free=FREE3))

    run(
        gradient,
        setup=PANELS[panel],
        accuracy=lambda g: {
            "fd_mismatch": np.abs(np.ravel(g)[-len(FREE3) :] - ref.gradient).max()
            / max(np.abs(ref.gradient).max(), 1e-12)
        },
        rounds=2,
        panel=panel,
    )


@pytest.mark.parametrize("panel", ["joint", "surface"])
def test_hessian_vector(run, panel):
    ref = _difference(panel)
    direction = np.array([1.0, -0.5, 0.25])
    run(
        lambda cal: np.asarray(cal.hessian_vector(direction, free=FREE3)),
        setup=PANELS[panel],
        accuracy=lambda hv: {
            "fd_mismatch": np.abs(np.ravel(hv)[-3:] - ref.matrix @ direction).max()
            / max(np.abs(ref.matrix @ direction).max(), 1e-12)
        },
        rounds=2,
        panel=panel,
    )
