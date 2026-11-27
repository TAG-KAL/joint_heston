import numpy as np
from scipy.linalg import expm

from joint_heston import (
    DirectEuropean,
    Engine,
    LogLaguerre,
    benchmark,
    european,
    refine_surface,
)
from joint_heston.direct import gaussian_put, gaussian_put_d1, intrinsic


def test_log_operators():
    b = LogLaguerre(12, 6.0)
    assert np.max(np.abs(b.D1 + b.D1.T)) < 1e-12
    assert np.linalg.eigvalsh(b.D2)[-1] < 0
    assert np.linalg.norm(b.values(-1e-10) - b.values(1e-10)) < 1e-6
    J = b.translate(0.12)
    assert np.linalg.norm(J, 2) <= 1 + 1e-12
    assert np.max(np.abs(b.translate(-0.12) - J.T)) < 1e-12
    assert np.max(np.abs(b.translate(0) - np.eye(b.dim))) < 1e-12
    J = b.gaussian_jump(0, 0.12, 48)
    assert np.max(np.abs(J - J.T)) < 1e-12
    assert np.linalg.norm(J, 2) <= 1 + 1e-12


def test_constant_variance_analytic():
    b = LogLaguerre(32, 8.0)
    sa = 0.15
    mu = -sa * sa / 2
    var = 0.046
    carry = 0.03
    t = 0.15
    a = lambda x: gaussian_put(x, mu, sa)
    G = carry * b.D1 + 0.5 * var * (b.D2 - b.D1)
    f = b.project_function(
        lambda x: (
            carry * gaussian_put_d1(x, mu, sa)
            + 0.5
            * var
            * np.exp(-0.5 * ((x + mu) / sa) ** 2)
            / (sa * np.sqrt(2 * np.pi))
        ),
        128,
    )
    y = b.project_function(lambda x: intrinsic(x) - a(x), 128)
    M = np.zeros((b.dim + 1, b.dim + 1))
    M[:-1, :-1] = G
    M[:-1, -1] = f
    y = (expm(t * M) @ np.r_[y, 1.0])[:-1]
    for x in [-0.15, -0.05, 0, 0.05, 0.15]:
        exact = gaussian_put(x, (carry - var / 2) * t, np.sqrt(var * t))
        assert abs(a(x) + b.values(x) @ y - exact) < 8e-5


def test_direct_surface_against_fourier_and_parity():
    p = benchmark()
    e = Engine(p, n=6)
    v = (0.028, 0.018)
    tau = 0.15
    d = DirectEuropean(e, log_modes=24, log_scale=6, jump_nodes=64, source_nodes=128)
    call = d.price(100, 100, tau, v).value
    ref = european(e, 100, 100, tau, v, cutoff=80, nodes=48)
    assert abs(call - ref) < 0.015
    for k in [85, 100, 115]:
        c = d.price(100, k, tau, v).value
        put = d.price(100, k, tau, v, "put").value
        assert abs(c - put - 100 * np.exp(-p.q * tau) + k * np.exp(-p.r * tau)) < 1e-11
    assert len(d._cache) == 1
    assert d.price(100, 95, 0, v).value == 5


def test_refinement_status():
    r = refine_surface(
        benchmark(),
        100,
        [100],
        0.04,
        (0.028, 0.018),
        levels=((3, 6), (4, 8)),
        atol=0,
        rtol=0,
    )
    assert r.status == "CONVERGENCE_UNVERIFIED" and len(r.history) == 2
