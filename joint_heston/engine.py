"""Completed conditional transform. All numerical results are finite-cutoff estimates."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import roots_legendre

from .admissibility import certify
from .analytical import affine
from .model import coefficients, state
from .spectral import (
    Basis,
    density_source,
    density_terms,
    finite_response,
    generators,
    reduced_bases,
)
from .spectral.laguerre import cutoff_setting, variance_cutoffs


@dataclass
class Result:
    value: complex
    reference: complex | None
    correction: complex | None
    certificate: object
    method: str
    cutoff: int | tuple[int, int]
    rank: int | None = None
    notes: str = "Finite cutoff; continuum convergence unverified."


class Engine:
    def __init__(self, params, n=16, density_nodes=48, allow_unclassified=False):
        self.params = params
        self.variance_shape = variance_cutoffs(n)
        n1, n2 = self.variance_shape
        self.variance_size = n1 * n2
        self.cutoff = cutoff_setting(self.variance_shape)
        self.density_nodes = int(density_nodes)
        self.allow_unclassified = allow_unclassified
        if self.density_nodes < 1:
            raise ValueError("Invalid cutoff or quadrature order")
        self.bases = tuple(
            Basis(f.k, f.s, m) for f, m in zip(params.factors, self.variance_shape)
        )
        self._density = None
        self._density_matrix = None
        self.reduction = None
        self._operator_cache = {}
        self._resolvent_cache = {}
        self._response_cache = {}
        self._full_cache = {}

    @property
    def n(self):
        """Common cutoff for algorithms requiring a square variance basis."""
        n1, n2 = self.variance_shape
        if n1 != n2:
            raise ValueError("This operation requires equal variance cutoffs")
        return n1

    @property
    def density(self):
        if self._density is None:
            self._density = density_terms(self.params, self.bases, self.density_nodes)
        return self._density

    def density_projection(self, weight):
        if weight == 0 or self.params.premium == 0:
            return (), None
        terms = self.density
        if self.variance_size <= 24**2 and self._density_matrix is None:
            # Sum products via a matrix multiply over quadrature terms, then
            # interleave row and column indices for column-major vectorization.
            n1, n2 = self.variance_shape
            left = np.stack([(q * B).ravel() for q, _, B in terms])
            right = np.stack([A.ravel() for _, A, _ in terms])
            product = (left.T @ right).reshape(n2, n2, n1, n1)
            matrix = product.transpose(0, 2, 1, 3).reshape(
                self.variance_size, self.variance_size
            )
            matrix.setflags(write=False)
            self._density_matrix = matrix
        return terms, self._density_matrix

    def operators(self, args):
        if args not in self._operator_cache:
            c = coefficients(self.params, args)
            # Avoid retaining many copies of the rational terms; shared single-factor arrays.
            if len(self._operator_cache) >= 128:
                self._operator_cache.pop(next(iter(self._operator_cache)))
            projection = self.density_projection(c.density_weight)
            self._operator_cache[args] = (
                c,
                generators(self.params, c, self.bases, *projection),
            )
        return self._operator_cache[args]

    def variance_resolvent(self, args, method="auto"):
        """C.13 canonical variance operator with reusable shifted solvers.

        Example: engine.variance_resolvent(args).shifted(zeta).solve(F) for
        coefficient arrays with leading axes (N1,N2). Terminal loadings p
        affect F only and share the generator's cached Schur decomposition.
        """
        from .numerics.variance_resolvent import VarianceResolvent

        key = (replace(args, p=(0, 0)), method)
        if key not in self._resolvent_cache:
            solver = VarianceResolvent(self, key[0], method)
            if len(self._resolvent_cache) == 4:
                self._resolvent_cache.pop(next(iter(self._resolvent_cache)))
            self._resolvent_cache[key] = solver
        return self._resolvent_cache[key]

    def initial(self, p):
        return np.outer(*(b.project(d) for b, d in zip(self.bases, p)))

    def evaluation(self, v):
        return tuple(b.values(x) for b, x in zip(self.bases, state(v)))

    def _check(self, args, tau, v):
        cert = certify(self.params, args, tau, v)
        if cert.status == "PROVEN_DIVERGENT":
            raise ValueError(cert.reason)
        if not cert.certified and not self.allow_unclassified:
            raise ValueError(f"{cert.status}: {cert.reason}")
        return cert

    def response(self, args, tau):
        key = (args, float(tau))
        if key not in self._response_cache:
            _c, (full, ref, cross, _) = self.operators(args)
            X = self.initial(args.p)
            if len(self._response_cache) >= 64:
                self._response_cache.pop(next(iter(self._response_cache)))
            W = finite_response(full, ref, cross, X, tau)
            W.setflags(write=False)
            self._response_cache[key] = W
        return self._response_cache[key]

    def full_solution(self, args, tau):
        key = (args, float(tau))
        if key not in self._full_cache:
            if len(self._full_cache) >= 64:
                self._full_cache.pop(next(iter(self._full_cache)))
            X = self.operators(args)[1][0].propagate(self.initial(args.p), tau)
            X.setflags(write=False)
            self._full_cache[key] = X
        return self._full_cache[key]

    def train(self, queries, rank):
        snapshots = []
        for a, t in queries:
            snapshots.append(self.response(a, t))
            snapshots.append(self.initial(a.p))
            C, D = affine(self.params, coefficients(self.params, a), a.p, t)
            snapshots.append(np.exp(C) * self.initial(D))
        self.reduction = reduced_bases(snapshots, rank)
        return self.reduction

    def evaluate(self, args, tau, v, method="triangular", time_nodes=12):
        v = state(v)
        cert = self._check(args, tau, v)
        if method not in ("triangular", "full", "continuum", "reduced"):
            raise ValueError("Unknown method")
        if tau == 0:
            return Result(
                np.exp(np.dot(args.p, v)),
                None,
                None,
                cert,
                "exact",
                self.cutoff,
                notes="Zero duration",
            )
        c = coefficients(self.params, args)
        # Exact constant solution whenever no state-dependent potential and terminal loading zero.
        if (
            args.p == (0, 0)
            and np.all(c.c == 0)
            and c.cross == 0
            and (c.density_weight == 0 or self.params.premium == 0)
        ):
            return Result(
                np.exp(tau * c.j),
                np.exp(tau * c.j),
                0j,
                cert,
                "exact",
                self.cutoff,
                notes="Constant solution",
            )
        C, D = affine(self.params, c, args.p, tau) if method != "full" else (None, None)
        h0 = np.exp(C + D @ v) if C is not None else None
        if (
            method != "full"
            and c.cross == c.ell12 == c.ell21 == c.d12 == 0
            and (c.density_weight == 0 or self.params.premium == 0)
        ):
            return Result(
                h0,
                h0,
                0j,
                cert,
                "exact_affine",
                self.cutoff,
                notes="Decoupled operator",
            )
        c, (full, ref, cross, _) = self.operators(args)
        l1, l2 = self.evaluation(v)
        X = self.initial(args.p)
        rank = None
        if method == "full":
            y = self.full_solution(args, tau)
            return Result(l1 @ y @ l2, None, None, cert, method, self.cutoff)
        if method == "triangular":
            W = self.response(args, tau)
        elif method == "reduced":
            if self.reduction is None:
                raise ValueError("Train a reduced basis first")
            U, V = self.reduction
            rank = min(U.shape[1], V.shape[1])
            Z = finite_response(
                full.reduce(U, V),
                ref.reduce(U, V),
                cross.reduce(U, V),
                U.T @ X @ V,
                tau,
            )
            W = U @ Z @ V.T
        else:
            nodes, weights = roots_legendre(time_nodes)
            W = np.zeros(full.shape, complex)
            for s, w in zip(tau * (nodes + 1) / 2, tau * weights / 2):
                C_s, D_s = affine(self.params, c, args.p, s)
                K = c.cross + c.ell21 * D_s[0] + c.ell12 * D_s[1] + c.d12 * D_s.prod()
                source = (
                    K
                    * np.exp(C_s)
                    * np.outer(*(b.project(d, 0.5) for b, d in zip(self.bases, D_s)))
                )
                if c.density_weight != 0 and self.params.premium != 0:
                    source += (
                        c.density_weight
                        * np.exp(C_s)
                        * density_source(
                            self.params, self.bases, D_s, self.density_nodes
                        )
                    )
                W += w * full.propagate(source, tau - s)
        corr = l1 @ W @ l2
        return Result(h0 + corr, h0, corr, cert, method, self.cutoff, rank)

    def compare(self, args, tau, v, larger_n, method="triangular"):
        a = self.evaluate(args, tau, v, method)
        b = Engine(
            self.params, larger_n, self.density_nodes, self.allow_unclassified
        ).evaluate(args, tau, v, method)
        return a, b, abs(a.value - b.value)

    def schedule(self, intervals, p=(0, 0)):
        """Full finite semigroup chronological composition, no analytic reference replacement."""
        X = self.initial(p)
        for args, t in reversed(intervals):
            if args.p != (0, 0):
                raise ValueError("Use explicit terminal p, not interval p")
            X = self.operators(args)[1][0].propagate(X, t)
        return X

    def sensitivity(
        self, args, tau, v, direction=None, argument=None, method="triangular"
    ):
        """Value and derivative of the same approximation (frozen bases if reduced)."""
        from .differentiation.matched import (
            argument_sensitivity,
            structural_sensitivity,
        )

        if (direction is None) == (argument is None):
            raise ValueError("Select exactly one sensitivity direction")
        if argument is not None:
            return argument_sensitivity(self, args, tau, v, argument, method)
        return structural_sensitivity(self, args, tau, v, direction, method)

    def second(self, args, tau, v, direction_x, direction_y=None, method="triangular"):
        from .differentiation.second_order import structural_second

        return structural_second(self, args, tau, v, direction_x, direction_y, method)

    def hessian(self, args, tau, v, indices=None, method="triangular"):
        from .differentiation.second_order import structural_hessian

        return structural_hessian(self, args, tau, v, indices, method)

    def jet(self, args, tau, v, orders, method="triangular", **kwargs):
        from .statistics.jets import mixed_jet

        return mixed_jet(self, args, tau, v, orders, method, **kwargs)

    def conditional_values(self, args, tau, states, method="triangular"):
        """One propagation, vectorized evaluation at many conditional variance states."""
        V = np.asarray(states, float)
        if (
            V.ndim != 2
            or V.shape[1] != 2
            or len(V) == 0
            or not np.isfinite(V).all()
            or np.any(V < 0)
        ):
            raise ValueError("Invalid conditional variance array")
        if self.params.premium != 0 and np.any(V.sum(1) == 0):
            raise ValueError("Singular initial state")
        self._check(args, tau, V[0])
        c = coefficients(self.params, args)
        if tau == 0:
            return np.exp(V @ np.asarray(args.p))
        if (
            args.p == (0, 0)
            and np.all(c.c == 0)
            and c.cross == 0
            and (c.density_weight == 0 or self.params.premium == 0)
        ):
            return np.full(len(V), np.exp(tau * c.j))
        l1, l2 = [b.values(V[:, i]) for i, b in enumerate(self.bases)]
        if method == "full":
            return np.einsum(
                "im,ij,jm->m", l1, self.full_solution(args, tau), l2, optimize=True
            )
        if method != "triangular":
            raise NotImplementedError("Batched evaluation supports triangular or full")
        C, D = affine(self.params, c, args.p, tau)
        return np.exp(C + V @ D) + np.einsum(
            "im,ij,jm->m", l1, self.response(args, tau), l2, optimize=True
        )
