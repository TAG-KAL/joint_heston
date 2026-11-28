import numpy as np
import pytest

from joint_heston import Arguments, Engine, benchmark

STATES = [(0.028, 0.018), (0.041, 0.013)]
ARGS = Arguments(z=8j, omega=1, p=(-0.4, -0.1))
TIME = 0.04


@pytest.mark.parametrize("method", ["full", "triangular"])
def test_backend_override_and_cached_batched_transform(method):
    engine = Engine(benchmark(), (3, 4), backend="schur")
    baseline = Engine(engine.params, (3, 4))
    expected = [baseline.evaluate(ARGS, TIME, v, method).value for v in STATES]
    cache = engine._full_cache if method == "full" else engine._response_cache
    backends = ("action", "dense", "tridiagonal", "contour")
    for count, backend in enumerate(backends, start=1):
        result = engine.evaluate(ARGS, TIME, STATES[0], method, backend=backend)
        assert result.backend == backend
        np.testing.assert_allclose(result.value, expected[0], rtol=1e-9, atol=1e-11)
        assert len(cache) == count
    batch = engine.conditional_values(ARGS, TIME, STATES, method)
    np.testing.assert_allclose(batch, expected, rtol=1e-9, atol=1e-11)
    assert len(cache) == len(backends) + 1
    engine.evaluate(ARGS, TIME, STATES[1], method, backend="schur")
    assert len(cache) == len(backends) + 1


def test_continuum_sources_use_the_selected_backend():
    engine = Engine(benchmark(), 3)
    args = Arguments(z=5j, omega=0.4)
    settings = {"method": "continuum", "time_nodes": 3}
    expected = engine.evaluate(args, TIME, STATES[0], **settings).value
    for backend in ("dense", "schur", "tridiagonal", "contour"):
        result = engine.evaluate(args, TIME, STATES[0], backend=backend, **settings)
        assert result.backend == backend
        np.testing.assert_allclose(result.value, expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("omega", [0, 1])
def test_high_frequency_contour_matches_dense_at_fifteen_minutes(omega):
    engine = Engine(benchmark(), (2, 3), backend="contour")
    args = Arguments(z=400j, omega=omega)
    time = 15 / (365 * 24 * 60)
    actual = engine.evaluate(args, time, STATES[0], "full")
    dense = engine.evaluate(args, time, STATES[0], "full", backend="dense")
    assert actual.backend == "contour"
    np.testing.assert_allclose(actual.value, dense.value, rtol=1e-9, atol=1e-11)


def test_invalid_backend_is_rejected_even_at_zero_duration():
    params = benchmark()
    with pytest.raises(ValueError):
        Engine(params, 3, backend="unknown")
    engine = Engine(params, 3)
    with pytest.raises(ValueError):
        engine.evaluate(Arguments(), 0, STATES[0], backend="unknown")


def test_reduced_basis_backends():
    engine = Engine(benchmark(), 4)
    engine.train([(Arguments(z=3j), TIME), (Arguments(z=9j, omega=1), TIME)], 2)
    expected = engine.evaluate(ARGS, TIME, STATES[0], "reduced").value
    result = engine.evaluate(ARGS, TIME, STATES[0], "reduced", backend="dense")
    np.testing.assert_allclose(result.value, expected, rtol=1e-10, atol=1e-12)
    for backend in ("schur", "tridiagonal", "contour"):
        with pytest.raises((ValueError, NotImplementedError), match="(?i)reduc"):
            engine.evaluate(ARGS, TIME, STATES[0], "reduced", backend=backend)
