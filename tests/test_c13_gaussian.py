"""Seed-anchored Gaussian jumps, their derivative tails and calibration path."""

import numpy as np
import pytest

from benchmarks.spectral.gaussian_banded_recurrence import reference
from benchmarks.workloads import joint
from joint_heston.spectral import gaussian_banded as gb
from joint_heston.spectral.log_algebra import gaussian_sequences


@pytest.mark.parametrize(
    "count,h,mu,sigma",
    [
        (24, 8, -0.05, 0.12),
        (512, 8, -0.05, 0.12),
        (80, 24, 0.05, 0.25),
        (80, 8, 0.50, 0.03),
        (80, 8, 0.0, 0.005),
    ],
)
def test_banded_prefix_and_analytical_scores(count, h, mu, sigma):
    actual, diag = gb.gaussian_banded_half(count, h, mu, sigma, derivatives=True)
    scales = np.array([1, sigma, sigma, sigma * sigma, sigma * sigma, sigma * sigma])
    expected = reference(count, h, mu, sigma)
    np.testing.assert_allclose(actual * scales, expected, rtol=0, atol=5e-13)
    assert diag.cutoff > count
    for diagnostic in (
        diag.tail_bound,
        diag.seed_residual,
        diag.refinement_change,
        diag.roundoff_correction,
    ):
        assert len(diagnostic) == 6 and max(diagnostic) <= 5e-13


def test_derivative_tail_transfer_bounds_truncation_error_at_small_cutoff():
    h, mu, sigma = 8.0, -0.05, 0.12
    count, cutoff = 18, 24
    data = gb._initial_data(h, mu, sigma, True)
    prefix, bounds, _, _ = gb._boundary_problem(cutoff, count, *data, 1e-14)
    error = np.max(abs(prefix - reference(count, h, mu, sigma)), axis=0)
    assert np.all(error <= bounds + 3e-15)
    assert error[0] > 1e-7  # Non-negligible provisional c_L=0 error.


def test_negative_half_mean_sign_and_grid_free_solution(monkeypatch):
    import joint_heston.spectral.log_algebra as log

    def forbidden(*args, **kwargs):
        pytest.fail("Ordinary jump law unexpectedly needed a quadrature grid")

    monkeypatch.setattr(log, "_real_half", forbidden)
    h, mu, sigma = 8.0, 0.081, 0.119
    pair = gaussian_sequences(10, h, mu, sigma, "banded")
    values = gaussian_sequences(10, h, mu, sigma, "banded", derivatives=False)
    units = [1, sigma, sigma, sigma**2, sigma**2, sigma**2]
    for i, sign in enumerate((1, -1)):
        ref = reference(20, h, sign * mu, sigma)
        np.testing.assert_allclose(
            pair[i] * units, ref * [1, sign, 1, 1, sign, 1], atol=1e-13
        )
        np.testing.assert_allclose(values[i][:, 0], pair[i][:, 0], atol=5e-13)


def test_hard_banded_law_reports_failure_and_uses_real_fallback():
    h, mu, sigma = 8.0, 0.5, 0.005
    with pytest.raises(ArithmeticError, match="check"):
        gb.gaussian_banded_half(80, h, mu, sigma, derivatives=True)
    with pytest.raises(ArithmeticError):
        gb.gaussian_banded_half(30, h, -0.05, 0.12, max_cutoff=30)
    result = gaussian_sequences(40, h, mu, sigma, "banded")
    expected = gaussian_sequences(40, h, mu, sigma, "real")
    for a, b in zip(result, expected):
        np.testing.assert_array_equal(a, b)


def test_banded_joint_calibration_matches_integrated_law():
    cal = joint()
    names = ("log_lambda_q", "log_sigma_j")

    def derivatives(method):
        cal.pricing_settings = dict(cal.pricing_settings, jump_method=method)
        cal.filter_settings = dict(cal.filter_settings, jump_method=method)
        return cal.analytic_jacobian(free=names)[0], cal.curvature(free=names).matrix

    for actual, expected in zip(derivatives("banded"), derivatives("real")):
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)


def test_subnormal_seed_does_not_erase_an_oscillatory_prefix():
    from joint_heston.spectral.log_algebra import (
        gaussian_hermite_rule,
        laguerre_functions,
    )

    h, mu, sigma, n = 8.0, 200.0, 0.03, 300
    with pytest.raises(ArithmeticError, match="seed"):
        gb.gaussian_banded_half(2 * n, h, mu, sigma)
    pos = gaussian_sequences(n, h, mu, sigma, "banded", derivatives=False)[0]
    z, w = gaussian_hermite_rule(64)
    reference = laguerre_functions(2 * n, h * (mu + sigma * z)) @ w
    assert pos[0, 0] == 0.0 and max(abs(pos[:, 0])) > 0.05
    np.testing.assert_allclose(pos[:, 0], reference, atol=1e-13, rtol=1e-12)


def test_extreme_sigma_physical_scores_and_integrated_default():
    # For h=8 and very large sigma, sigma*c0 tends to 1/(4*sqrt(2*pi)).
    sigma = 1e200
    values = gaussian_sequences(12, 8.0, 0.0, sigma)[0]
    alternative = gaussian_sequences(12, 8.0, 0.0, sigma, "banded")[0]
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(alternative, values)
    np.testing.assert_allclose(
        sigma * values[0, 0], 0.25 / np.sqrt(2 * np.pi), rtol=2e-12
    )
    with pytest.raises(ArithmeticError, match="floating-point range"):
        gaussian_sequences(12, 8.0, 0.0, 1e-155)
