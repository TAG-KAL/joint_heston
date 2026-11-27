"""Observed objective curvature with explicit numerical vs analytic provenance."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from ..contracts import Option
from ..differentiation.coordinates import chart_jet
from ..differentiation.direct_second import direct_second
from ..differentiation.realspace import direct_sensitivity
from ..engine import Engine
from ..pricing.unified import PricingEngine


@dataclass(frozen=True)
class Curvature:
    matrix: np.ndarray
    gradient: np.ndarray
    eigenvalues: np.ndarray
    names: tuple
    method: str
    maximum_refinement_change: float | None
    notes: str


def calibration_curvature(calibration, P=None, free=None, method="auto", step=1e-4):
    """Exact finite static European objective Hessian; general joint objective
    uses Richardson differences of matching finite gradients. No Fisher claim.
    """
    P = calibration.model if P is None else P
    chart = calibration.chart
    x = chart.encode(P)
    names = tuple(chart.names if free is None else free)
    idx = [chart.names.index(k) for k in names]
    d = np.eye(len(x))[idx]
    qs = calibration.data.quotes
    if (
        not names
        or len(set(idx)) != len(idx)
        or step <= 0
        or method not in ("auto", "analytic", "difference")
    ):
        raise ValueError("Invalid curvature controls")
    analytic = not calibration.data.returns and all(
        isinstance(q.contract, Option) and not q.contract.exercise for q in qs
    )
    if not analytic and method != "difference":
        from .joint_curvature import analytic_joint_curvature, supported

        allquotes = list(qs) + [
            q for Q in calibration.data.concurrent_quotes.values() for q in Q
        ]
        if (
            not calibration.data.returns or calibration.filter_method == "laguerre"
        ) and all(supported(q) for q in allquotes):
            return analytic_joint_curvature(calibration, P, names)
        if method == "analytic":
            raise NotImplementedError(
                "Unsupported quote or filter for analytic joint Hessian"
            )
    if analytic and method != "difference":
        pr = PricingEngine(Engine(P, calibration.n), **calibration.pricing_settings)
        r = calibration.evaluate(P).residuals
        weight = solve_triangular(calibration.chol.T, r, lower=False)
        J = np.empty((len(qs), len(idx)))
        H = np.zeros((len(idx), len(idx)))
        for i, dx in enumerate(d):
            for j, dy in enumerate(d[: i + 1]):
                jet = chart_jet(chart, x, dx, dy)
                u = jet.a[2].copy()
                v = jet.a[1].copy()
                uv = jet.a[3].copy()
                if P.restricted_mode:
                    u[17] = v[17] = uv[17] = 0.0
                for k, q in enumerate(qs):
                    out = direct_second(pr.options, q.contract, q.S, q.v, u, v)
                    extra = (
                        direct_sensitivity(
                            pr.options, q.contract, q.S, q.v, uv
                        ).derivative
                        if np.any(uv)
                        else 0.0
                    )
                    H[i, j] += weight[k] * (out.mixed + extra)
                    J[k, i] = out.first_x
                H[j, i] = H[i, j]
        J = solve_triangular(calibration.chol, J, lower=True)
        H += J.T @ J
        grad = J.T @ r
        change = None
        label = "ANALYTIC_FINITE_EUROPEAN_HESSIAN"
    else:
        if calibration.filter_method == "particle" and calibration.data.returns:
            raise ValueError(
                "Resampling likelihood is not a smooth deterministic objective; use particle-specific uncertainty methods"
            )
        grad = calibration.local_jacobian(P, x, names, step)[2]
        est = []
        for factor in (1.0, 0.5):
            hess = []
            for j in idx:
                h = step * factor * max(1, abs(x[j]))
                dx = np.eye(len(x))[j] * h
                xp = x + dx
                xm = x - dx
                gp = calibration.local_jacobian(chart.decode(xp), xp, names, step)[2]
                gm = calibration.local_jacobian(chart.decode(xm), xm, names, step)[2]
                hess.append((gp - gm) / (2 * h))
            est.append(np.column_stack(hess))
        H = (4 * est[1] - est[0]) / 3
        change = float(np.max(abs(H - est[1])))
        H = (H + H.T) / 2
        label = "REFINED_NUMERICAL_JOINT_HESSIAN"
    return Curvature(
        H,
        grad,
        np.linalg.eigvalsh(H),
        names,
        label,
        change,
        "Observed finite objective curvature, not automatically Fisher information or a sampling covariance.",
    )
