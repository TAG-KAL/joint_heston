"""Stationary and chronological transform observables, reusable GMM calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, roots_genlaguerre

from ..constraints import Coordinates
from ..engine import Engine
from ..model import Arguments
from ..spectral import stationary
from .information import information


def stationary_moments(engine, measure="P"):
    P, bases, residual = stationary(engine.params, engine.n, measure)
    C = []
    for target, src in zip(engine.bases, bases):
        x, w = roots_genlaguerre(engine.n, src.k - 1)
        v = src.s * x
        C.append((src.values(v) * (w * np.exp(-gammaln(src.k)))) @ target.values(v).T)
    return C[0].T @ P @ C[1], residual


@dataclass(frozen=True)
class MomentFeature:
    """One selected real/imaginary transform or mixed cumulant observation.
    v=None averages the full finite transform over a stationary law. For mixed
    jets specify conditional v; stationary cumulants use separate feature design.
    """

    args: Arguments
    duration: float
    target: float
    v: tuple | None = None
    component: str = "real"
    stationary_measure: str = "P"
    derivatives: tuple = ()  # ((argument,order),...)
    cumulant: bool = False
    schedule: tuple = ()  # optional chronological interval args, dt; terminal args.p

    def evaluate(self, E):
        if self.component not in ("real", "imag"):
            raise ValueError("Feature component must be real/imag")
        if self.derivatives:
            if self.v is None or self.schedule:
                raise NotImplementedError(
                    "Mixed jets currently conditional, single interval"
                )
            orders = dict(self.derivatives)
            J = E.jet(self.args, self.duration, self.v, orders)
            x = (J.cumulants if self.cumulant else J.derivatives)[
                tuple(orders.values())
            ]
        elif self.schedule:
            # Full finite chronological composition; certify each segment for
            # zero terminal loading only is insufficient to certify product.
            # Restrict this convenience API to bounded pure characteristic schedules.
            if (
                self.args.p != (0, 0)
                or any(
                    np.real(a.z) != 0
                    or a.omega not in (0, 1)
                    or a.gamma != (0, 0, 0)
                    or a.xi != 0
                    for a, t in self.schedule
                )
                or len({a.omega for a, t in self.schedule}) != 1
            ):
                raise ValueError(
                    "Schedule feature supports bounded single-measure characteristic products"
                )
            X = E.schedule(self.schedule, p=self.args.p)
            x = (
                np.sum(stationary_moments(E, self.stationary_measure)[0] * X)
                if self.v is None
                else E.evaluation(self.v)[0] @ X @ E.evaluation(self.v)[1]
            )
        elif self.v is None:
            if (
                np.real(self.args.z) != 0
                or self.args.p != (0, 0)
                or self.args.gamma != (0, 0, 0)
                or self.args.xi != 0
                or not 0 <= np.real(self.args.omega) <= 1
            ):
                raise ValueError(
                    "Stationary feature restricted to bounded transform moments; wider stationary domains need independent proof"
                )
            X = E.full_solution(self.args, self.duration)
            x = np.sum(stationary_moments(E, self.stationary_measure)[0] * X)
        else:
            x = E.evaluate(self.args, self.duration, self.v).value
        return float(np.real(x) if self.component == "real" else np.imag(x))


def fit_gmm(params, features, cov, free, n=6, bounds=None, maxiter=40, sample_size=1):
    features = tuple(features)
    chart = Coordinates(params, strict_boundary=True)
    x = chart.encode(params)
    ids = [chart.names.index(k) for k in free]
    C = np.asarray(cov, float)
    if (
        not features
        or not ids
        or len(set(ids)) != len(ids)
        or C.shape != (len(features),) * 2
    ):
        raise ValueError("Invalid GMM inputs")
    L = np.linalg.cholesky(C)
    target = np.array([f.target for f in features])

    def model(y):
        z = x.copy()
        z[ids] = y
        return chart.decode(z)

    def raw(y):
        E = Engine(model(y), n)
        return np.array([f.evaluate(E) for f in features]) - target

    def res(y):
        return np.linalg.solve(L, raw(y))

    box = (-np.inf, np.inf) if bounds is None else tuple(np.asarray(bounds, float).T)
    sol = least_squares(res, x[ids], bounds=box, jac="3-point", max_nfev=maxiter)
    J = L @ sol.jac
    return model(sol.x), sol, information(J, C, sample_size=sample_size)
