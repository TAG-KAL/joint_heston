"""Joint physical observation likelihood and conditional Q quote calibration.
No Fourier pricing or Fourier return inversion is used by this workflow.
Uses analytic direct European/return tangents and matched operator-difference
fallbacks for measurement/event/other contract derivatives.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, minimize

from ..constraints import Coordinates, diagnostics
from ..engine import Engine
from ..observations import DirectReturnFilter, ParticleFilter
from ..observations.smoothing import quote_operator
from ..pricing.unified import PricingEngine
from ..spectral import stationary
from ..spectral.laguerre import cutoff_setting, variance_cutoffs


@dataclass(frozen=True)
class Evaluation:
    loss: float
    residuals: np.ndarray
    log_likelihood: float
    log_evidence: np.ndarray
    history: object
    diagnostics: dict


@dataclass(frozen=True)
class CalibrationResult:
    parameters: object
    free: tuple
    coordinates: np.ndarray
    objective: float
    success: bool
    message: str
    history: object
    residuals: np.ndarray
    gradient: np.ndarray | None
    information: np.ndarray | None
    information_rank: int | None
    uncertainty: np.ndarray | None
    optimizer: object
    diagnostics: dict

    @property
    def filtered_states(self):
        if self.history is None:
            return None
        return getattr(
            self.history, "filtered_means", getattr(self.history, "means", None)
        )

    @property
    def smoothed_states(self):
        if self.history is None:
            return None
        return getattr(self.history, "smoothed_means", None)

    def profiled_information(self, targets):
        if self.information is None:
            raise ValueError("No information matrix requested")
        t = [self.free.index(a) for a in targets]
        n = [i for i in range(len(self.free)) if i not in t]
        I = self.information
        A = I[np.ix_(t, t)]
        if n:
            B = I[np.ix_(t, n)]
            A = A - B @ np.linalg.pinv(I[np.ix_(n, n)], hermitian=True) @ B.T
        return (A + A.T) / 2


class JointCalibration:
    def __init__(
        self,
        model,
        data,
        n=4,
        pricing_settings=None,
        filter_settings=None,
        filter_method="laguerre",
        particles=1024,
        substeps=12,
        seed=0,
        strict_boundary=True,
        return_weight=1.0,
        min_eigenvalue=1e-5,
    ):
        self.model = model
        self.data = data
        shape = variance_cutoffs(n)
        self.n = cutoff_setting(shape)
        self.pricing_settings = pricing_settings or {
            "log_modes": 16,
            "log_scale": 8.0,
            "quad_nodes": 96,
            "jump_nodes": 32,
        }
        self.filter_settings = (
            filter_settings
            if filter_settings is not None
            else (
                {}
                if filter_method in ("positive_grid", "guarded_grid")
                else {"log_modes": 16, "log_scale": 12.0, "jump_nodes": 32}
            )
        )
        self.filter_method = filter_method
        self.particles = particles
        self.substeps = substeps
        self.seed = seed
        self.chart = Coordinates(model, strict_boundary)
        self.return_weight = return_weight
        self.min_eigenvalue = min_eigenvalue
        if (
            filter_method
            not in (
                "laguerre",
                "positive",
                "positive_grid",
                "guarded_grid",
                "cell_laguerre",
                "marginal_cells",
                "particle",
            )
            or return_weight < 0
            or min(shape) < 3
        ):
            raise ValueError("Invalid calibration controls")
        q = data.quotes
        C = (
            np.diag([x.error_scale**2 for x in q])
            if data.static_covariance is None
            else np.asarray(data.static_covariance, float)
        )
        if C.shape != (len(q), len(q)) or not np.allclose(C, C.T):
            raise ValueError("Invalid static covariance")
        self.chol = np.linalg.cholesky(C) if len(q) else C

    def _quote_loglik(self, pricer, i):
        qs = self.data.concurrent_quotes[i]
        C = (
            np.diag([q.error_scale**2 for q in qs])
            if i not in self.data.quote_covariances
            else np.asarray(self.data.quote_covariances[i], float)
        )
        if C.shape != (len(qs), len(qs)) or not np.allclose(C, C.T):
            raise ValueError("Invalid concurrent covariance")
        L = np.linalg.cholesky(C)
        norm = 2 * np.log(np.diag(L)).sum() + len(qs) * np.log(2 * np.pi)

        def likelihood(V):
            raw = np.array(
                [pricer.batch(q.contract, q.S, V, q.quantity) - q.value for q in qs]
            )
            r = solve_triangular(L, raw, lower=True)
            return -0.5 * ((r * r).sum(0) + norm)

        return likelihood

    def evaluate(self, P=None):
        P = self.model if P is None else P
        d = diagnostics(P)
        if d["spd_min"] < self.min_eigenvalue or not d["boundary_certified"]:
            raise ValueError("Calibration parameter not admissible in selected region")
        E = Engine(P, self.n)
        pr = PricingEngine(E, **self.pricing_settings)
        data = self.data
        raw = np.array(
            [pr.price(q.contract, q.S, q.v, q.quantity) - q.value for q in data.quotes]
        )
        r = solve_triangular(self.chol, raw, lower=True) if len(raw) else raw
        H = None
        ll = 0.0
        evidence = np.empty(0)
        if data.returns:
            callbacks = {i: self._quote_loglik(pr, i) for i in data.concurrent_quotes}
            if self.filter_method == "laguerre":
                F = DirectReturnFilter(E, **self.filter_settings)
                if data.initial_variance is None:
                    p = stationary(P, self.n)[0].ravel(order="F")
                else:
                    p = np.outer(*E.evaluation(data.initial_variance)).ravel(order="F")
                updates = {i: quote_operator(E, cb) for i, cb in callbacks.items()}
                H = F.smooth(data.returns, data.durations, p, updates)
                ll = H.log_likelihood
                evidence = H.log_evidence
                d["filter_status"] = H.status
                if data.initial_variance is not None:
                    sm = H.smoothed_means.copy()
                    sc = H.smoothed_covariances.copy()
                    sp = H.smoothed.copy()
                    sm[0] = data.initial_variance
                    sc[0] = 0
                    sp[0] = p
                    H = replace(
                        H, smoothed_means=sm, smoothed_covariances=sc, smoothed=sp
                    )
                if H.status == "SIGNED_MOMENTS_WARNING":
                    d["filter_warning"] = (
                        "Negative covariance or mean in finite spectral approximation; refine or use particles."
                    )
            elif self.filter_method in (
                "positive",
                "positive_grid",
                "guarded_grid",
                "cell_laguerre",
                "marginal_cells",
            ):
                from ..observations.cell_laguerre import CellLaguerreFilter
                from ..observations.guarded_grid import GuardedGridFilter
                from ..observations.marginal_cells import MarginalCellLaguerreFilter
                from ..observations.positive import PositiveReturnFilter
                from ..observations.positive_grid import PositiveGridFilter

                cls = {
                    "positive": PositiveReturnFilter,
                    "positive_grid": PositiveGridFilter,
                    "guarded_grid": GuardedGridFilter,
                    "cell_laguerre": CellLaguerreFilter,
                    "marginal_cells": MarginalCellLaguerreFilter,
                }[self.filter_method]
                settings = self.filter_settings.copy()
                if self.filter_method == "guarded_grid":
                    settings.setdefault("include", data.initial_variance)
                F = cls(E, **settings)
                p = (
                    F.stationary(data.durations[0])
                    if data.initial_variance is None
                    else F.initial(data.initial_variance)
                )
                H = F.run(data.returns, data.durations, p, callbacks)
                ll = H.log_likelihood
                evidence = H.log_evidence
                d["filter_status"] = H.status
                d["maximum_kernel_repair"] = max(
                    x.maximum_repair_l1 for x in H.diagnostics
                )
                if self.filter_method in ("positive_grid", "guarded_grid"):
                    d["maximum_variance_grid_exit_mass"] = max(
                        x.maximum_variance_grid_exit_mass for x in H.diagnostics
                    )
                if self.filter_method in ("cell_laguerre", "marginal_cells"):
                    d["maximum_predictive_cell_repair"] = max(
                        x.predictive_repair_l1 for x in H.diagnostics
                    )
                    d["maximum_conditioned_cell_repair"] = max(
                        x.conditioned_repair_l1 for x in H.diagnostics
                    )
                if self.filter_method == "guarded_grid":
                    d["maximum_predictive_grid_exit"] = max(
                        x.predictive_variance_exit for x in H.diagnostics
                    )
                    d["maximum_conditioned_grid_exit"] = max(
                        x.conditioned_variance_exit for x in H.diagnostics
                    )
                    d["maximum_predictive_return_loss"] = max(
                        x.predictive_return_loss for x in H.diagnostics
                    )
            else:
                if data.initial_variance is None:
                    raise ValueError(
                        "Particle workflow requires supplied initial variance; no independent gamma stationary substitution"
                    )
                H = ParticleFilter(P, self.particles, self.substeps, self.seed).run(
                    data.returns,
                    data.durations,
                    data.initial_variance,
                    callbacks,
                    smooth=True,
                )
                ll = H.log_likelihood
                d["filter_status"] = "PARTICLE_APPROXIMATION"
                d["minimum_ess"] = float(H.effective_sizes.min())
        return Evaluation(
            float(0.5 * r @ r - self.return_weight * ll), r, float(ll), evidence, H, d
        )

    def _chart_direction(self, x, j, h):
        """Natural-coordinate chart tangent from the analytic chart jet (C.10.2e).

        Only at the strict-boundary max kink, where the chart is not
        differentiable, the central difference of the decoded chart is used.
        """
        try:
            return self.chart.direction(x, np.eye(len(x))[j])
        except ValueError as e:
            if "nondifferentiable" not in str(e):
                raise
            from ..differentiation.structural import natural_vector

            step = np.eye(len(x))[j] * h
            return (
                natural_vector(self.chart.decode(x + step))
                - natural_vector(self.chart.decode(x - step))
            ) / (2 * h)

    def _hybrid_uses_exact_jets(self):
        """Whether the hybrid gradient should use the exact analytic jets.

        local_jacobian is exact only for static European/discrete-barrier
        quotes and the plain direct Laguerre return chain. Concurrent quote
        operators (C.10.14d with a moving quote projection), other static
        contracts, other filters and the restricted chart are central
        differences there, an O(step^2) error (about 1e-7 at step=1e-4). The
        analytic joint jets differentiate the same finite objective exactly
        at comparable cost, so use them whenever they support the objective.
        """
        from ..contracts import Barrier, Option
        from .joint_curvature import supported

        data = self.data
        if self.filter_method == "particle":
            return False
        restricted = self.model.restricted_mode
        approximate = any(
            not isinstance(q.contract, (Option, Barrier)) or restricted
            for q in data.quotes
        ) or bool(
            data.returns
            and (
                data.concurrent_quotes or self.filter_method != "laguerre" or restricted
            )
        )
        if not approximate:
            return False
        quotes = [
            *data.quotes,
            *(q for qs in data.concurrent_quotes.values() for q in qs),
        ]
        return all(supported(q) for q in quotes) and (
            not data.returns
            or self.filter_method
            in ("laguerre", "cell_laguerre", "positive_grid", "guarded_grid")
        )

    def local_jacobian(self, P, coordinates=None, free=None, step=1e-4):
        """Hybrid derivative of the same finite objective. Analytic direct European
        prices, physical return kernels and stationary prior; numerical chart
        derivatives and quote/event multiplication directions are explicit.
        """
        from ..contracts import Barrier, Option
        from ..differentiation.realspace import direct_sensitivity
        from ..differentiation.stationary import stationary_direction
        from ..differentiation.structural import basis_value_direction
        from ..observations.scores import direct_filter_score

        names = tuple(self.chart.names if free is None else free)
        ids = [self.chart.names.index(k) for k in names]
        x = (
            self.chart.encode(P)
            if coordinates is None
            else np.asarray(coordinates, float)
        )
        E = Engine(P, self.n)
        pr = PricingEngine(E, **self.pricing_settings)
        data = self.data
        base = self.evaluate(P)
        qs = data.quotes
        use_filter = bool(
            data.returns and self.filter_method == "laguerre" and not P.restricted_mode
        )
        if use_filter:
            F = DirectReturnFilter(E, **self.filter_settings)
            updates = {
                i: quote_operator(E, self._quote_loglik(pr, i))
                for i in data.concurrent_quotes
            }
            if data.initial_variance is None:
                p = stationary(P, self.n)[0].ravel(order="F")
            else:
                p = np.outer(*E.evaluation(data.initial_variance)).ravel(order="F")
        J = []
        scores = []
        grad = []
        for j in ids:
            h = step * max(1.0, abs(x[j]))
            delta = np.zeros_like(x)
            delta[j] = h
            pp = self.chart.decode(x + delta)
            pm = self.chart.decode(x - delta)
            d = self._chart_direction(x, j, h)
            Ep = Engine(pp, self.n)
            Em = Engine(pm, self.n)
            prp = PricingEngine(Ep, **self.pricing_settings)
            prm = PricingEngine(Em, **self.pricing_settings)
            dr = []
            for q in qs:
                if isinstance(q.contract, (Option, Barrier)) and not P.restricted_mode:
                    dr.append(
                        direct_sensitivity(
                            pr.options, q.contract, q.S, q.v, d
                        ).derivative
                    )
                else:
                    dr.append(
                        (
                            prp.price(q.contract, q.S, q.v, q.quantity)
                            - prm.price(q.contract, q.S, q.v, q.quantity)
                        )
                        / (2 * h)
                    )
            col = (
                solve_triangular(self.chol, np.array(dr), lower=True)
                if len(dr)
                else np.empty(0)
            )
            J.append(col)
            if use_filter:
                if data.initial_variance is None:
                    dp = stationary_direction(P, self.n, d)[1].ravel(order="F")
                else:
                    parts = d[:10].reshape(2, 5)
                    a, b = E.evaluation(data.initial_variance)
                    da, db = [
                        basis_value_direction(bas, vi, part[1], part[2])
                        for bas, vi, part in zip(E.bases, data.initial_variance, parts)
                    ]
                    dp = (np.outer(da, b) + np.outer(a, db)).ravel(order="F")
                qd = {}
                for i, (B, sh) in updates.items():
                    Bp, sp = quote_operator(Ep, self._quote_loglik(prp, i))
                    Bm, sm = quote_operator(Em, self._quote_loglik(prm, i))
                    qd[i] = (np.exp(sp - sh) * Bp - np.exp(sm - sh) * Bm) / (2 * h)
                res = direct_filter_score(
                    F, data.returns, data.durations, p, dp, d, updates, qd
                )
                sc = res.contributions
                ll_d = res.adjoint_score
            elif data.returns:
                plus, minus = self.evaluate(pp), self.evaluate(pm)
                sc = (plus.log_evidence - minus.log_evidence) / (2 * h)
                ll_d = (plus.log_likelihood - minus.log_likelihood) / (2 * h)
            else:
                sc = np.empty(0)
                ll_d = 0.0
            scores.append(sc)
            grad.append(base.residuals @ col - self.return_weight * ll_d)
        return np.column_stack(J), np.column_stack(scores), np.asarray(grad)

    def analytic_jacobian(self, P=None, coordinates=None, free=None):
        from .joint_curvature import analytic_joint_jacobian

        return analytic_joint_jacobian(
            self, self.model if P is None else P, coordinates, free
        )

    def curvature(self, P=None, free=None, method="auto", step=1e-4, base_loss=None):
        from .curvature import calibration_curvature

        return calibration_curvature(self, P, free, method, step, base_loss)

    def hessian_vector(self, direction, P=None, free=None):
        """Apply the observed finite objective Hessian in free chart coordinate order."""
        from .joint_curvature import hessian_vector_operator

        return hessian_vector_operator(self, self.model if P is None else P, free)(
            direction
        )

    def contour_adjoint_gradient(self, P=None, free=None):
        """Finite scalar objective gradient in the selected chart coordinates."""
        from .joint_curvature import contour_adjoint_curvature

        return contour_adjoint_curvature(
            self,
            self.model if P is None else P,
            tuple(self.chart.names if free is None else free),
        )

    def contour_adjoint_hessian_vector(self, direction, P=None, free=None):
        """Apply the directional adjoint of the finite calibration objective."""
        from .joint_curvature import contour_adjoint_curvature

        return contour_adjoint_curvature(
            self,
            self.model if P is None else P,
            tuple(self.chart.names if free is None else free),
            direction=direction,
        )

    def verify(self, P=None, configurations=None, policy=None):
        from .verification import ValidationPolicy, verify_calibration

        return verify_calibration(
            self, P, configurations, ValidationPolicy() if policy is None else policy
        )

    def fit_verified(self, *args, **kwargs):
        from .verification import fit_verified

        return fit_verified(self, *args, **kwargs)

    def fit(
        self,
        free=None,
        bounds=None,
        maxiter=50,
        information=True,
        step=1e-4,
        gradient="hybrid",
        optimizer="auto",
    ):
        if optimizer not in ("auto", "trust", "trust-hvp"):
            raise ValueError("Unknown optimizer")
        if optimizer in ("trust", "trust-hvp") and gradient not in (
            "analytic",
            "contour-adjoint",
        ):
            raise ValueError("Trust-region solver requires matching analytic curvature")
        if gradient not in (
            "hybrid",
            "difference",
            "adjoint",
            "analytic",
            "contour-adjoint",
        ):
            raise ValueError("Unknown gradient method")
        names = tuple(self.chart.names if free is None else free)
        idx = [self.chart.names.index(k) for k in names]
        x0 = self.chart.encode(self.model)
        if not names or len(set(idx)) != len(idx):
            raise ValueError("Select distinct free coordinates")

        def decode(y):
            x = x0.copy()
            x[idx] = y
            return self.chart.decode(x)

        cache = {}

        def ev(y):
            key = tuple(y)
            if key not in cache:
                if len(cache) > 40:
                    cache.clear()
                cache[key] = self.evaluate(decode(y))
            return cache[key]

        exact_hybrid = gradient == "hybrid" and self._hybrid_uses_exact_jets()

        def compute_jacobian(y):
            if exact_hybrid:
                xx = x0.copy()
                xx[idx] = y
                from .joint_curvature import analytic_joint_jacobian

                try:
                    return analytic_joint_jacobian(
                        self, decode(y), xx, names, base=ev(y)
                    )
                except (ArithmeticError, NotImplementedError, ValueError):
                    # Max-kink chart or unmatched jet: labelled hybrid tangent.
                    return self.local_jacobian(decode(y), xx, names, step)
            if gradient in ("analytic", "contour-adjoint"):
                xx = x0.copy()
                xx[idx] = y
                from .joint_curvature import analytic_joint_jacobian

                return analytic_joint_jacobian(self, decode(y), xx, names, base=ev(y))
            if gradient in ("hybrid", "adjoint") and self.filter_method != "particle":
                xx = x0.copy()
                xx[idx] = y
                return self.local_jacobian(decode(y), xx, names, step)
            # Central differences of finite outputs, used both for scores and curvature diagnostic.
            ev(y)
            out = []
            scores = []
            g = []
            for k in range(len(y)):
                h = step * max(1, abs(y[k]))
                d = np.zeros(len(y))
                d[k] = h
                a, b = ev(y + d), ev(y - d)
                out.append((a.residuals - b.residuals) / (2 * h))
                scores.append((a.log_evidence - b.log_evidence) / (2 * h))
                g.append((a.loss - b.loss) / (2 * h))
            return np.column_stack(out), np.column_stack(scores), np.array(g)

        jac_cache = {}

        def jac(y):
            key = tuple(y)
            if key not in jac_cache:
                jac_cache.clear()
                jac_cache[key] = compute_jacobian(y)
            return jac_cache[key]

        y = x0[idx]
        ev(y)  # fail immediately if starting model is not evaluable
        if gradient == "analytic":
            jac(y)  # validate supported smooth objective before optimizer
        if gradient == "contour-adjoint":
            from .contour_adjoint import contour_adjoint_operator

            @lru_cache(maxsize=1)
            def adjoint_at(point):
                return contour_adjoint_operator(
                    self, decode(point), names, base=ev(point)
                )

            @lru_cache(maxsize=1)
            def scalar_gradient(point):
                value = adjoint_at(point)()
                return value, self.last_contour_adjoint.copy()

            def adj(point):
                return scalar_gradient(tuple(point))[0]

            adj(y)
        if gradient == "adjoint":
            from ..contracts import Option

            if (
                self.data.returns
                or self.model.restricted_mode
                or any(
                    not isinstance(q.contract, Option) or q.contract.exercise
                    for q in self.data.quotes
                )
            ):
                raise NotImplementedError(
                    "Shared pricing adjoint optimizer currently requires static European quotes in extended chart"
                )
            from ..differentiation.pricing_adjoint import european_adjoint

            def adj(y):
                P = decode(y)
                r = ev(y).residuals
                pr = PricingEngine(Engine(P, self.n), **self.pricing_settings)
                xx = x0.copy()
                xx[idx] = y
                # Analytic chart directions (chart_jet), not decoded differences.
                dirs = [
                    self._chart_direction(xx, j, step * max(1.0, abs(xx[j])))
                    for j in idx
                ]
                weights = solve_triangular(self.chol.T, r, lower=False)
                queries = [(q.contract, q.S, q.v) for q in self.data.quotes]
                a = european_adjoint(pr.options, queries, weights, dirs, time_nodes=17)
                if a.status != "REFINEMENT_TOLERANCE_MET":
                    # Use matching tangent gradient rather than uncertified adjoint integral.
                    xx = x0.copy()
                    xx[idx] = y
                    return self.local_jacobian(P, xx, names, step)[2]
                return a.gradient

        def loss(y):
            try:
                return ev(y).loss
            except (
                ValueError,
                OverflowError,
                FloatingPointError,
                RuntimeError,
                np.linalg.LinAlgError,
            ):
                return 1e20

        if optimizer in ("trust", "trust-hvp"):
            from scipy.optimize import Bounds

            box = None if bounds is None else Bounds(*np.asarray(bounds, float).T)
            from .joint_curvature import hessian_vector_operator

            @lru_cache(maxsize=1)
            def hessian_at(point):
                if gradient == "contour-adjoint":
                    return adjoint_at(point)
                return hessian_vector_operator(
                    self, decode(point), names, ev(point).loss
                )

            @lru_cache(maxsize=1)
            def curvature_at(point):
                # One analytic Hessian per iterate. Its gradient row is the
                # same finite-objective score, so the analytic optimizer reuses
                # it instead of rebuilding the jets for jac at that point.
                return self.curvature(
                    decode(point), names, method="analytic", base_loss=ev(point).loss
                )

            curvature = (
                {"hessp": lambda x, v: hessian_at(tuple(x))(v)}
                if optimizer == "trust-hvp"
                else {"hess": lambda x: curvature_at(tuple(x)).matrix}
            )
            if gradient == "contour-adjoint":
                gradient_function = adj
            elif optimizer == "trust":

                def gradient_function(y):
                    return curvature_at(tuple(y)).gradient.copy()

            else:

                def gradient_function(y):
                    return jac(y)[2]

            opt = minimize(
                loss,
                y,
                method="trust-constr",
                bounds=box,
                jac=gradient_function,
                **curvature,
                options={"maxiter": maxiter, "gtol": 1e-7},
            )
        elif gradient in ("adjoint", "contour-adjoint"):
            opt = minimize(
                loss,
                y,
                method="L-BFGS-B",
                bounds=bounds,
                jac=adj,
                options={"maxiter": maxiter},
            )
        elif not self.data.returns:

            def residual(y):
                try:
                    return ev(y).residuals
                except (
                    ValueError,
                    OverflowError,
                    FloatingPointError,
                    RuntimeError,
                    np.linalg.LinAlgError,
                ):
                    return np.full(len(self.data.quotes), 1e10)

            box = (
                (-np.inf, np.inf)
                if bounds is None
                else tuple(np.asarray(bounds, float).T)
            )
            opt = least_squares(
                residual,
                y,
                bounds=box,
                jac=(lambda y: jac(y)[0])
                if gradient in ("hybrid", "analytic")
                else "3-point",
                max_nfev=maxiter,
                diff_step=step,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
        elif self.filter_method == "particle":
            opt = minimize(
                loss, y, method="Powell", bounds=bounds, options={"maxiter": maxiter}
            )
        else:
            opt = minimize(
                loss,
                y,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "finite_diff_rel_step": step},
                jac=(lambda y: jac(y)[2])
                if gradient in ("hybrid", "analytic")
                else "3-point",
            )
        P = decode(opt.x)
        final = ev(opt.x)
        I = None
        rank = None
        unc = None
        grad = None
        d = final.diagnostics.copy()
        if information:
            try:
                J, S, grad = jac(opt.x)
                I = J.T @ J + self.return_weight**2 * S.T @ S
                rank = int(np.linalg.matrix_rank(I))
                unc = np.linalg.inv(I) if rank == len(names) else None
                d["information_note"] = (
                    "Quote Gauss-Newton + empirical observation-score outer products; not proven Fisher information or sampling covariance. No uncertainty reported if rank deficient."
                )
                if self.filter_method == "particle" and self.data.returns:
                    d["information_note"] += (
                        " Particle likelihood score contributions are unavailable; information contains static quotes only."
                    )
            except (
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ):
                d["information_note"] = (
                    "Finite-difference information failed; inspect admissibility/refinement."
                )
        d["gradient_method"] = (
            "Analytic chart, direct European/discrete event and return-kernel tangents; concurrent quote and unsupported contract directions use consistent central differences."
            if gradient == "hybrid" and self.filter_method != "particle"
            else "Finite differences of matching numerical objective; particle optimization derivative-free."
        )
        if exact_hybrid:
            d["gradient_method"] = (
                "Hybrid resolved to the analytic finite joint jets (exact score of the same objective); labelled central-difference tangents only where the jets decline."
            )
        if (
            gradient == "hybrid"
            and not exact_hybrid
            and self.filter_method in ("positive", "positive_grid", "guarded_grid")
        ):
            d["gradient_method"] = (
                "Analytic static quote tangents; numerical derivatives of the selected positive finite likelihood."
            )
        if gradient == "analytic":
            d["gradient_method"] = (
                "Analytic finite joint Taylor score including moving quote quadrature and chart derivatives."
            )
        if gradient == "adjoint":
            d["gradient_method"] = (
                "Shared real-space pricing adjoint with quadrature refinement and matched tangent fallback."
            )
        if gradient == "contour-adjoint":
            d["gradient_method"] = (
                "Shared contour adjoint with matched finite directional fallback."
            )
            grad, d["contour_adjoint"] = scalar_gradient(tuple(opt.x))
        return CalibrationResult(
            P,
            names,
            opt.x.copy(),
            final.loss,
            bool(opt.success),
            str(opt.message),
            final.history,
            final.residuals,
            grad,
            I,
            rank,
            unc,
            opt,
            d,
        )
