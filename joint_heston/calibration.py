"""Local joint transform-moment fitting, with analytic endpoint Jacobians.

This is a research estimator for observed or synthetic transform features. It is
not a complete likelihood or a market-data quote observation model (Volume E).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .engine import Engine
from .structural import NAMES, from_natural, natural_vector, structural_tangent


@dataclass(frozen=True)
class Observation:
    args: object
    tau: float
    v: tuple
    target: complex
    weight: float = 1.0


def fit_transform_features(params, observations, free, bounds, n=8, max_nfev=40):
    """Least squares on real/imaginary transform features; local box-constrained fit.

    Choose bounds and free coordinates that preserve C positive definite and
    structural admissibility throughout. Nonadmissible trial points raise.
    The residual and Jacobian use the SAME full finite Galerkin approximation.
    """
    obs = list(observations)
    ids = [NAMES.index(x) for x in free]
    x0 = natural_vector(params)
    if (
        not obs
        or not ids
        or len(set(ids)) != len(ids)
        or any(o.weight <= 0 or o.args.omega not in (0, 1) for o in obs)
    ):
        raise ValueError(
            "Need endpoint observations, positive weights and distinct free coordinates"
        )
    last = None
    stored = None

    def both(y):
        nonlocal last, stored
        if last is not None and np.array_equal(y, last):
            return stored
        x = x0.copy()
        x[ids] = y
        E = Engine(from_natural(params, x), n)
        r = []
        J = []
        for o in obs:
            value = E.evaluate(o.args, o.tau, o.v, "full").value
            scale = np.sqrt(o.weight)
            res = scale * (value - o.target)
            ds = (
                np.array(
                    [
                        structural_tangent(E, o.args, o.tau, o.v, np.eye(19)[i])[1]
                        for i in ids
                    ]
                )
                * scale
            )
            r.extend([res.real, res.imag])
            J.extend([ds.real, ds.imag])
        last = y.copy()
        stored = np.array(r), np.array(J)
        return stored

    sol = least_squares(
        lambda y: both(y)[0],
        x0[ids],
        jac=lambda y: both(y)[1],
        bounds=bounds,
        max_nfev=max_nfev,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )
    x = x0.copy()
    x[ids] = sol.x
    return from_natural(params, x), sol


def profiled_information(jac, cov, targets):
    """GMM information and nuisance-profiled target information, with rank diagnostics."""
    J = np.asarray(jac, float)
    C = np.asarray(cov, float)
    I = J.T @ np.linalg.solve(C, J)
    t = np.array(targets, int)
    n = np.array([i for i in range(I.shape[0]) if i not in t], int)
    It = I[np.ix_(t, t)]
    if len(n):
        B = I[np.ix_(t, n)]
        A = I[np.ix_(n, n)]
        It = It - B @ np.linalg.pinv(A, hermitian=True) @ B.T
    return I, (It + It.T) / 2, np.linalg.matrix_rank(I)
