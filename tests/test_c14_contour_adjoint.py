"""Independent dense affine, normalized likelihood and chart checks for C.14.15."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from examples.benchmark_performance_v09 import V, joint
from joint_heston import Engine, JointCalibration, LogLaguerre, Option, Quote, benchmark
from joint_heston.direct import Tensor3
from joint_heston.numerics.canonical import ShiftedCanonical
from joint_heston.numerics.contour_adjoint import contour_adjoint
from joint_heston.pricing.realspace import RealGenerator
from joint_heston.workflow.contour_adjoint import contour_adjoint_operator


def test_conjugate_adjoint_mixed_contraction_matches_dense_affine_block(monkeypatch):
    rng = np.random.default_rng(917)
    g = RealGenerator(Engine(benchmark(), (1, 2)), LogLaguerre(3), "Q")
    size = g.size
    count, columns = 6, 2
    terminal, sources = rng.normal(size=(2, count, size, columns))
    w, wd = rng.normal(size=(2, size, columns))
    ops = [None] + [
        Tensor3(g.shape, [(0.3, tuple(rng.normal(size=(n, n)) for n in g.shape))])
        for _ in range(count - 1)
    ]
    t = 0.035
    calls = []
    original = ShiftedCanonical.solve_modes

    def solve(self, *args, **kw):
        calls.append(self.adjoint)
        return original(self, *args, **kw)

    monkeypatch.setattr(ShiftedCanonical, "solve_modes", solve)
    grad, hvp, report = contour_adjoint(
        g.canonical,
        t,
        terminal,
        w,
        ops,
        sources=sources,
        weight_direction=wd,
    )
    assert len(calls) == 4 * report.node_evaluations
    assert sum(calls) == 2 * report.node_evaluations

    def block(i):
        return slice(i * size, (i + 1) * size)

    dimension = count * size + columns
    matrix = np.zeros((dimension, dimension))
    seed = np.vstack([terminal.reshape(-1, columns), np.eye(columns)])
    for k in range(count):
        matrix[block(k), block(k)] = g.G.dense()
        matrix[block(k), -columns:] = sources[k]
        if k:
            matrix[block(k), block(0)] = ops[k].dense()
        if k in (3, 5):
            matrix[block(k), block(1)] = ops[k - 1].dense()
            matrix[block(k), block(k - 1)] = ops[1].dense()
    value = (expm(t * matrix) @ seed)[:-columns].reshape(count, size, columns)
    np.testing.assert_allclose(
        grad, [np.vdot(w, value[i]) for i in (2, 4)], atol=2e-12, rtol=5e-12
    )
    np.testing.assert_allclose(
        hvp,
        [np.vdot(w, value[i + 1]) + np.vdot(wd, value[i]) for i in (2, 4)],
        atol=2e-12,
        rtol=5e-12,
    )
    at_zero = contour_adjoint(
        g.canonical, 0, terminal, w, ops, sources=sources, weight_direction=wd
    )
    np.testing.assert_allclose(at_zero[0], [np.vdot(w, terminal[i]) for i in (2, 4)])
    np.testing.assert_allclose(
        at_zero[1],
        [np.vdot(w, terminal[i + 1]) + np.vdot(wd, terminal[i]) for i in (2, 4)],
    )


@pytest.mark.parametrize("fixed_initial", [False, True])
def test_joint_reverse_likelihood_and_weight_tangent_match_forward_and_difference(
    fixed_initial,
):
    ordinary = joint()
    put = Quote(Option(95, 0.06, "put"), 100, V, 1.8, 0.6)
    q = ordinary.data.quotes[0]
    data = replace(
        ordinary.data,
        initial_variance=V if fixed_initial else None,
        quotes=(*ordinary.data.quotes, put),
        static_covariance=np.array([[0.36, 0.018], [0.018, 0.25]]),
        concurrent_quotes={0: ordinary.data.concurrent_quotes[0], 1: (put, q)},
        quote_covariances={
            0: ordinary.data.quote_covariances[0],
            1: np.array([[1.0, 0.08], [0.08, 0.7]]),
        },
    )
    cal = JointCalibration(
        ordinary.model,
        data,
        n=3,
        pricing_settings=ordinary.pricing_settings,
        filter_settings=ordinary.filter_settings,
    )
    names = ("log_shape1", "log_scale2", "log_sigma_j", "log_lambda_p")
    v = np.array([0.1, -0.15, 0.25, 0.3])
    action = contour_adjoint_operator(cal, cal.model, names)
    gradient = action()
    assert cal.last_contour_adjoint["method"] == "contour_adjoint", (
        cal.last_contour_adjoint
    )
    assert len(cal.last_contour_adjoint["reports"]) == 3
    hvp = action(v)
    assert cal.last_contour_adjoint["method"] == "contour_adjoint", (
        cal.last_contour_adjoint
    )
    np.testing.assert_allclose(
        gradient, cal.analytic_jacobian(free=names)[2], rtol=2e-8, atol=4e-9
    )
    np.testing.assert_allclose(
        hvp, cal.hessian_vector(v, free=names), rtol=2e-8, atol=4e-9
    )
    chart = cal.chart
    point = chart.encode(cal.model)
    along = np.zeros_like(point)
    along[[chart.names.index(k) for k in names]] = v
    h = 1.0e-4
    gp, gm = (
        cal.analytic_jacobian(chart.decode(point + step * along), free=names)[2]
        for step in (h, -h)
    )
    np.testing.assert_allclose(hvp, (gp - gm) / (2 * h), rtol=1e-5, atol=4e-8)


def test_storage_guard_preserves_selected_directional_likelihood():
    cal = joint()
    cal.filter_settings = dict(cal.filter_settings, observation_method="directed")
    names = ("log_shape1", "log_lambda_q")
    vector = np.array([0.2, -0.4])
    action = contour_adjoint_operator(cal, cal.model, names)
    actual = action(vector)
    assert cal.last_contour_adjoint["method"] == "directional_fallback"
    np.testing.assert_allclose(actual, cal.hessian_vector(vector, free=names))
