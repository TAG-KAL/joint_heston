"""Observed objective curvature with explicit numerical vs analytic provenance."""

from dataclasses import dataclass

import numpy as np

from ..contracts import Option


@dataclass(frozen=True)
class Curvature:
    matrix: np.ndarray
    gradient: np.ndarray
    eigenvalues: np.ndarray
    names: tuple
    method: str
    maximum_refinement_change: float | None
    notes: str


def calibration_curvature(
    calibration, P=None, free=None, method="auto", step=1e-4, base_loss=None
):
    """Exact finite static European objective Hessian; general joint objective
    uses Richardson differences of matching finite gradients. No Fisher claim.
    """
    P = calibration.model if P is None else P
    chart = calibration.chart
    x = chart.encode(P)
    names = tuple(chart.names if free is None else free)
    idx = [chart.names.index(k) for k in names]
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
    if method != "difference":
        from .joint_curvature import analytic_joint_curvature, supported

        if analytic:
            return analytic_joint_curvature(
                calibration, P, names, european=True, base_loss=base_loss
            )
        allquotes = list(qs) + [
            q for Q in calibration.data.concurrent_quotes.values() for q in Q
        ]
        if (
            not calibration.data.returns
            or calibration.filter_method == "laguerre"
            or calibration.filter_method == "cell_laguerre"
            or calibration.filter_method in ("positive_grid", "guarded_grid")
            and calibration.filter_settings.get("variance_nodes") is not None
        ) and all(supported(q) for q in allquotes):
            return analytic_joint_curvature(calibration, P, names, base_loss=base_loss)
        if method == "analytic":
            raise NotImplementedError(
                "Unsupported quote or filter for analytic joint Hessian"
            )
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
