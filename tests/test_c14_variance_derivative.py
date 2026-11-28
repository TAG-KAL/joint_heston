"""Check batched variance derivatives against the signed Laguerre matrix."""

import numpy as np
import pytest

from joint_heston.spectral import Basis


@pytest.mark.parametrize("transpose", [False, True])
def test_batched_complex_variance_differentiation(transpose):
    b = Basis(1.4, 0.02, 48)
    rng = np.random.default_rng(14)
    rows = rng.normal(size=(b.n, 3, 8)) + 1j * rng.normal(size=(b.n, 3, 8))
    x = rows[:, :, ::2]
    # Explicit ordinary variance derivative in the signed Laguerre basis.
    q = np.r_[1.0, np.cumprod(np.sqrt(np.arange(1, b.n) / (b.k + np.arange(b.n - 1))))]
    i, j = np.indices((b.n, b.n))
    D = np.triu((-1.0) ** (i + j + 1) * q[None, :] / (b.s * q[:, None]), 1)
    expected = ((D.T if transpose else D) @ x.reshape(b.n, -1)).reshape(x.shape)
    actual = b.differentiate(x, transpose)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=2e-12)
