"""Fast C.13.8 variance operators and the stable complex-tilt multiplication."""

import numpy as np
import pytest
from scipy.special import gammaln

from joint_heston.spectral import recurrences
from joint_heston.spectral.laguerre import Basis
from joint_heston.spectral.variance_connection import _gauss_rows
from joint_heston.spectral.variance_multiplication import (
    _binomial,
    _factor_data,
    _log_q,
    sqrt_factor_action,
    variance_derivative,
)


def loop_derivative(x, k, s, transpose):
    n = len(x)
    ratio = recurrences.adjacent_ratios(k, n - 1)
    y = np.zeros_like(x, dtype=np.result_type(x, float))
    if transpose:
        for j in range(n - 1):
            y[j + 1] = ratio[j] * (x[j] / s - y[j])
    else:
        for j in reversed(range(n - 1)):
            y[j] = ratio[j] * (x[j + 1] / s - y[j + 1])
    return y


def loop_factor(x, k, s, transpose):
    n = len(x)
    q, qt = _log_q(k, n), _log_q(k + 0.5, n)
    pref = 0.25 * np.log(s) + 0.5 * (gammaln(k + 0.5) - gammaln(k))
    y = np.zeros_like(x, dtype=np.result_type(x, float)).reshape(n, -1)
    x = x.reshape(n, -1)
    for m, a in enumerate(_binomial(0.5, n)):
        count = n - m
        diagonal = a * np.exp(pref + q[m:] - qt[:count])
        if transpose:
            y[:count] += diagonal[:, None] * x[m:]
        else:
            y[m:] += diagonal[:, None] * x[:count]
    return y


@pytest.mark.parametrize("n", [1, 2, 17, 256, 300, 2100])
@pytest.mark.parametrize("k,s", [(0.9, 0.02), (7.5, 0.04), (0.2, 3.0)])
@pytest.mark.parametrize("transpose", [False, True])
def test_operators_match_reference_recurrences(n, k, s, transpose):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((n, 2, 3)) + 1j * rng.standard_normal((n, 2, 3))
    d = variance_derivative(x, k, s, transpose)
    ref = loop_derivative(x, k, s, transpose)
    assert d.shape == x.shape and d.dtype == ref.dtype
    np.testing.assert_allclose(d, ref, rtol=0, atol=1e-13 * abs(ref).max())
    y = sqrt_factor_action(x, k, s, transpose)
    ref = loop_factor(x, k, s, transpose)
    assert y.shape == (n, 6)
    # Componentwise against |L| |x|; the FFT recursion runs only above 2048.
    scale = loop_factor(abs(x.real) + abs(x.imag), k, s, transpose)
    assert np.all(abs(y - ref) <= 1e-11 * scale + 1e-300)


@pytest.mark.parametrize("n", [5, 40])
def test_leverage_action_matches_dense(n):
    b = Basis(1.3, 0.05, n)
    x = np.random.default_rng(1).standard_normal((n, 4))
    M = b.R @ b.D
    np.testing.assert_allclose(b.leverage_action(x), M @ x, atol=1e-12 * abs(M).max())
    np.testing.assert_allclose(
        b.leverage_action(x, transpose=True), M.T @ x, atol=1e-12 * abs(M).max()
    )


def independent_complex_gram(b, delta, t, nodes=4096):
    # Real gamma(k+delta) Gauss rule with exp(-t V) kept in the integrand.
    n, k, s = b.n, b.k, b.s
    y, rows = _gauss_rows(n, k + delta, nodes)
    F = _factor_data(n, k, delta, 0.0, 0)[0] @ rows
    return s**delta * (F * np.exp(-s * t * y)) @ F.T


@pytest.mark.parametrize(
    "k,s,t,n", [(0.9, 0.02, 40j, 64), (0.9, 0.02, 10 + 40j, 128), (2.0, 0.5, 1j, 128)]
)
@pytest.mark.parametrize("delta", [0.5, 1.0])
def test_complex_tilt_gram_is_stable(k, s, t, n, delta):
    b = Basis(k, s, n)
    B = b.multiply(delta, t)
    ref = independent_complex_gram(b, delta, t)
    np.testing.assert_allclose(B, ref, rtol=0, atol=1e-11 * abs(ref).max())
    Bre = np.diag(b.multiply(delta, t.real))
    assert np.all(abs(B) <= np.sqrt(np.outer(Bre, Bre)) * (1 + 1e-10))


def test_complex_tilt_batch_mixes_stable_and_fallback_nodes():
    b = Basis(0.9, 0.02, 64)
    ts = np.array([1.0, 40j, 3 + 0.1j])
    batch = b.multiplication_family((0, 0.5, 1), ts)
    for jet, delta in zip(batch, (0, 0.5, 1)):
        for value, t in zip(jet.value, ts):
            np.testing.assert_allclose(
                value, b.multiply(delta, t), rtol=0, atol=1e-13 * abs(value).max()
            )


def test_complex_tilt_jets_refuse_cancellation():
    b = Basis(0.9, 0.02, 64)
    with pytest.raises(ArithmeticError, match="cancellation"):
        b.multiplication_jet(1.0, 40j)
    # Small cutoffs keep the exact factor route for complex jets.
    Basis(0.9, 0.02, 8).multiplication_jet(1.0, 40j)
