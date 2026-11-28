"""Public matrix-free Woodbury paths compared with the same finite Taylor model."""

import numpy as np
import pytest

from joint_heston import (
    DirectEuropean,
    DirectReturnFilter,
    Engine,
    LogLaguerre,
    benchmark,
)
from joint_heston.numerics.canonical import CanonicalGenerator
from joint_heston.pricing.realspace import RealGenerator


@pytest.mark.parametrize("backend", ["matrix_free_contour", "matrix_free_krylov"])
def test_matrix_free_public_pricing_and_posterior_action(backend, monkeypatch):
    engine = Engine(benchmark(), (2, 3))
    spot, strike, dt, v = 100, 98, 0.025, (0.028, 0.018)
    kwargs = {"log_modes": 3, "log_scale": 8.0, "jump_nodes": 16}
    price = DirectEuropean(engine, **kwargs).price(spot, strike, dt, v).value
    filt = DirectReturnFilter(engine, **kwargs, observation_method="directed")
    posterior = np.ones(engine.variance_size)
    observed = filt.observation_action(0.012, dt, posterior)

    def forbidden(*args):
        pytest.fail("Matrix-free propagation requested an assembled variance block")

    monkeypatch.setattr(CanonicalGenerator, "polynomial", forbidden)
    solver = DirectEuropean(engine, **kwargs, propagation=backend)
    actual = solver.price(spot, strike, dt, v).value
    np.testing.assert_allclose(actual, price, rtol=1e-9, atol=2e-11)
    directed = DirectReturnFilter(
        engine, **kwargs, propagation=backend, observation_method="directed"
    )
    np.testing.assert_allclose(
        directed.observation_action(0.012, dt, posterior),
        observed,
        rtol=3e-10,
        atol=2e-11,
    )
    if backend == "matrix_free_contour":
        assert directed.generator.last_contour.node_evaluations > 0


def test_oversized_variance_blocks_use_matrix_free_shifts_for_rational_propagation():
    g = RealGenerator(Engine(benchmark(), (5, 6)), LogLaguerre(8), propagation="auto")
    g._auto_matrix_budget = 64 * 1024
    assert not g.use_contour(1)
    assert not g.use_contour(2)
    for backend in ("contour", "krylov"):
        g.propagation = backend
        assert g._canonical_backend is g.canonical.matrix_free


def test_separable_contour_enclosure_bounds_dense_support_and_admits_stiff_case():
    g = RealGenerator(Engine(benchmark(), (3, 5)), LogLaguerre(6), "Q", stock=True)
    dense = g.G.dense()
    hermitian, skew = (dense + dense.T) / 2, (dense - dense.T) / (2j)
    for slope in (-2, 0, 0.4, 2):
        actual = np.linalg.eigvalsh(hermitian + slope * skew)[-1]
        assert g.canonical.matrix_free._support_upper(slope) >= actual - 1e-12

    large = RealGenerator(Engine(benchmark(), 24), LogLaguerre(8), "P").canonical
    assert large.matrix_free.enclosure(0.025, 5) < 5
    assert not {"blocks", "A0", "A1", "A2"}.intersection(vars(large))
