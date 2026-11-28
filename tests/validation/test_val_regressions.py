"""Guards for audited defects that have been fixed (moved from test_val_known_issues)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from joint_heston import Arguments, Engine
from joint_heston.analytical.mobius import endpoint_action, scalar_solution
from joint_heston.model import coefficients
from validation.scenarios import get


def _riccati_ode(alpha, b, c, t):
    """D' = alpha D^2 + b D + c, (log y)' = -alpha D, from zero."""

    def rhs(_, y):
        D = y[0] + 1j * y[1]
        dD = alpha * D * D + b * D + c
        dl = -alpha * D
        return [dD.real, dD.imag, dl.real, dl.imag]

    y = solve_ivp(rhs, (0, t), [0, 0, 0, 0], method="DOP853", rtol=1e-12, atol=1e-14).y[
        :, -1
    ]
    return y[0] + 1j * y[1], y[2] + 1j * y[3]


@pytest.mark.parametrize(
    "z, t", [(50j, 40.0), (200j, 40.0), (8j, 300.0), (-1 + 60j, 25.0)]
)
def test_scalar_solution_scaled_form_matches_ode(z, t):
    """Fixed 2026-11-27: unscaled cosh/sinh overflowed once Re(d) t / 2 > ~710."""
    P = get("benchmark").params
    c = coefficients(P, Arguments(z=z, omega=1))
    f = P.factor2
    D, logy = scalar_solution(f.alpha, c.b[1], c.c[1], 0.0, t)
    D_ref, logy_ref = _riccati_ode(f.alpha, c.b[1], c.c[1], t)
    assert abs(D - D_ref) <= 1e-8 * max(1, abs(D_ref))
    assert abs(logy - logy_ref) <= 1e-9 * max(1, abs(logy_ref))


def test_endpoint_propagator_finite_at_large_frequency_times_maturity():
    """Fixed 2026-11-27: exp(b t)/G**2 was inf/inf = NaN; true entries ~1e-158."""
    P = get("benchmark").params
    c = coefficients(P, Arguments(z=50j, omega=1))
    with np.errstate(over="raise", invalid="raise"):
        out = endpoint_action(P.factor2, c.b[1], c.c[1], 40.0, np.eye(6)[:, :1])
    assert np.all(np.isfinite(out))
    assert 0 < abs(out[0, 0]) < 1e-150


def test_long_maturity_high_frequency_transform_is_evaluable():
    s = get("benchmark")
    value = (
        Engine(s.params, 6)
        .evaluate(Arguments(z=200j, omega=1), 40.0, s.variance, "triangular")
        .value
    )
    assert np.isfinite(value) and abs(value) <= 1


@pytest.mark.parametrize("backend", ["schur", "tridiagonal"])
def test_krylov_variance_backends_work_at_n16(backend):
    """Fixed 2026-11-27: the termwise log-norm bound (~34 vs exact -0.57) stalled Krylov."""
    s = get("benchmark")
    args = Arguments(z=5j, omega=0.4, p=(0.3, -0.2))
    ref = (
        Engine(s.params, 16)
        .evaluate(args, 0.5, (0.04, 0.05), "full", backend="dense")
        .value
    )
    value = (
        Engine(s.params, 16, backend=backend)
        .evaluate(args, 0.5, (0.04, 0.05), "full")
        .value
    )
    assert abs(value - ref) < 1e-9


def test_complex_tilt_multiplication_bounded_at_n64():
    """Complex-tilt C.13.7 Gram obeys Cauchy-Schwarz (was ~1e2 violation at n=64)."""
    from joint_heston.spectral.laguerre import Basis

    b = Basis(0.9, 0.02, 64)
    t = 40j
    B = np.asarray(b.multiply(1.0, t))
    Bre = np.asarray(
        b.multiply(1.0, t.real)
    )  # |E[l_m V e^{-tV} l_n]| <= CS bound at Re t
    bound = np.sqrt(np.outer(np.abs(np.diag(Bre)), np.abs(np.diag(Bre))))
    assert np.all(np.abs(B) <= 1.01 * bound + 1e-12)


def test_option_pricer_calls_and_puts_satisfy_parity():
    """Calls are priced from the cash put by exact parity (call_parity default)."""
    from validation import measure

    errs = measure.option_pricer_errors("benchmark_decoupled", 6, 24, 0.15)
    assert np.abs(errs["parity"]).max() < 1e-8
