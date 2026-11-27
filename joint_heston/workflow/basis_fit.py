"""Simultaneous structural and contract-basis fit using marks/funding observations.
The contract anchor is parameterized, not falsely determined from funding alone.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares, minimize

from ..contracts.perpetuals import LinearPerpetual
from ..contracts.settlement import AnchoredInversePerpetual, PeriodicFunding
from .calibration import JointCalibration


@dataclass(frozen=True)
class BasisFitResult:
    parameters: object
    contracts: dict
    objective: float
    success: bool
    message: str
    information: np.ndarray | None
    labels: tuple
    rank: int | None
    optimizer: object
    history: object
    notes: str = "Finite objective; contract intercept identification requires marks or an explicit anchor."


def fit_model_and_basis(
    calibration, contracts, structural_free=(), basis_free=None, bounds=None, maxiter=40
):
    """Quotes with instrument_id use corresponding contract basis. PeriodicFunding
    quote wrappers retain their payment convention but substitute the fitted anchor.
    Other observations remain unchanged, including concurrent filtering quotes.
    Bounds are ordered structural coordinates then selected basis coordinates.
    """
    base = calibration.model
    chart = calibration.chart
    x = chart.encode(base)
    ids = [chart.names.index(n) for n in structural_free]
    contracts = dict(contracts)
    if any(
        not isinstance(c, (LinearPerpetual, AnchoredInversePerpetual))
        for c in contracts.values()
    ):
        raise ValueError("Basis contracts must be anchored perpetuals")
    bf = {
        k: tuple(v)
        for k, v in (basis_free or {k: (0, 1, 2) for k in contracts}).items()
    }
    positions = [(k, i) for k, inds in bf.items() for i in inds]
    if (
        any(k not in contracts or i not in (0, 1, 2) for k, i in positions)
        or len(set(positions)) != len(positions)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid free coordinates")
    start = np.r_[x[ids], [contracts[k].basis[i] for k, i in positions]]
    labels = tuple(structural_free) + tuple(f"{k}.basis{i}" for k, i in positions)
    if not len(start):
        raise ValueError("No free parameters")

    def decode(y):
        xx = x.copy()
        xx[ids] = y[: len(ids)]
        P = chart.decode(xx)
        bs = {k: list(c.basis) for k, c in contracts.items()}
        for val, (k, i) in zip(y[len(ids) :], positions):
            bs[k][i] = val
        return P, {k: replace(c, basis=tuple(bs[k])) for k, c in contracts.items()}

    def evaluate(y):
        P, cs = decode(y)
        data = calibration.data

        def change(q):
            key = q.instrument_id
            if key is None:
                return q
            if key not in cs:
                raise ValueError("Unknown instrument_id: " + key)
            c = (
                replace(q.contract, contract=cs[key])
                if isinstance(q.contract, PeriodicFunding)
                else cs[key]
            )
            return replace(q, contract=c)

        data = replace(
            data,
            quotes=tuple(map(change, data.quotes)),
            concurrent_quotes={
                i: tuple(map(change, qs)) for i, qs in data.concurrent_quotes.items()
            },
        )
        ca = JointCalibration(
            P,
            data,
            n=calibration.n,
            pricing_settings=calibration.pricing_settings,
            filter_settings=calibration.filter_settings,
            filter_method=calibration.filter_method,
            particles=calibration.particles,
            substeps=calibration.substeps,
            seed=calibration.seed,
            strict_boundary=chart.strict_boundary,
            return_weight=calibration.return_weight,
            min_eigenvalue=calibration.min_eigenvalue,
        )
        return ca.evaluate()

    evaluate(start)
    I = None
    rank = None
    if calibration.data.returns:

        def loss(y):
            try:
                return evaluate(y).loss
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                OverflowError,
                np.linalg.LinAlgError,
            ):
                return 1e20

        opt = minimize(
            loss,
            start,
            method="Powell" if calibration.filter_method == "particle" else "L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter},
        )
    else:

        def res(y):
            try:
                return evaluate(y).residuals
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                OverflowError,
                np.linalg.LinAlgError,
            ):
                return np.full(len(calibration.data.quotes), 1e10)

        box = (
            (-np.inf, np.inf) if bounds is None else tuple(np.asarray(bounds, float).T)
        )
        opt = least_squares(
            res,
            start,
            bounds=box,
            max_nfev=maxiter,
            jac="3-point",
            xtol=1e-10,
            gtol=1e-10,
            ftol=1e-10,
        )
        I = opt.jac.T @ opt.jac
        rank = int(np.linalg.matrix_rank(I))
    P, cs = decode(opt.x)
    final = evaluate(opt.x)
    return BasisFitResult(
        P,
        cs,
        final.loss,
        bool(opt.success),
        str(opt.message),
        I,
        labels,
        rank,
        opt,
        final.history,
    )
