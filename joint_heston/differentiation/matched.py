"""Sensitivity of the actual selected transform approximation.
Analytic endpoint directions and reference derivative; intermediate structural
operator directions use a central difference (explicitly labelled).
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm_frechet
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..analytical import affine
from ..model import coefficients
from ..spectral import Tensor
from .arguments import argument_derivative, derivative_operator
from .propagation import FIRST_ORDER_PAIRS, ring_propagate
from .structural import (
    basis_value_direction,
    endpoint_direction,
    projection_direction,
)


@dataclass(frozen=True)
class Sensitivity:
    value: complex
    derivative: complex
    method: str
    differentiation: str


def tangent_action(G, D, x, dx, t):
    """Matrix-free Frechet action for any pair of LinearOperators; supports multiple RHS."""
    n = G.shape[0]

    def mv(a):
        a = np.asarray(a).reshape(-1)
        u, v = a[:n], a[n:]
        return np.r_[G @ u, D @ u + G @ v]

    def rmv(a):
        a = np.asarray(a).reshape(-1)
        u, v = a[:n], a[n:]
        return np.r_[G.H @ u + D.H @ v, G.H @ v]

    op = LinearOperator(
        (2 * n, 2 * n), matvec=mv, rmatvec=rmv, dtype=np.result_type(G.dtype, D.dtype)
    )
    if t == 0:
        return x.copy(), dx.copy()
    y = expm_multiply(t * op, np.concatenate([x, dx], axis=0), traceA=0.0)
    return y[:n], y[n:]


def _difference(A, B, h):
    return Tensor(
        A.shape,
        [(q / (2 * h), a, b) for q, a, b in A.terms]
        + [(-q / (2 * h), a, b) for q, a, b in B.terms],
    )


def _ref_direction(P, c, p, t, v, dc, da, dk, dp):
    C, D = affine(P, c, p, t)
    h0 = np.exp(C + D @ v)
    dlog = t * dc.j
    for i, f in enumerate(P.factors):
        M = np.array([[c.b[i], c.c[i]], [-f.alpha, 0]], complex)
        dM = np.array([[dc.b[i], dc.c[i]], [-da[i], 0]], complex)
        A, B = expm_frechet(t * M, t * dM)
        a = A @ np.array([p[i], 1])
        b = B @ np.array([p[i], 1]) + A @ np.array([dp[i], 0])
        # use branch-consistent denominator log for shape differentiation
        from ..analytical.mobius import scalar_solution

        _, logy = scalar_solution(f.alpha, c.b[i], c.c[i], p[i], t)
        dlog += v[i] * (b[0] - D[i] * b[1]) / a[1] - dk[i] * logy - f.k * b[1] / a[1]
    return h0, h0 * dlog


def _solve(E, A, t, v, full_d, ref_d, dX, dl, reference, method, label):
    E._check(A, t, v)
    _, (full, ref, _, _) = E.operators(A)
    X = E.initial(A.p)
    l = E.evaluation(v)
    if method == "reduced":
        if E.reduction is None:
            raise ValueError("Train reduction first")
        U, V = E.reduction
        full, ref, full_d, ref_d = [g.reduce(U, V) for g in (full, ref, full_d, ref_d)]
        X = U.T @ X @ V
        dX = U.T @ dX @ V
        l = (U.T @ l[0], V.T @ l[1])
        dl = (U.T @ dl[0], V.T @ dl[1])
    shape = full.shape

    def krylov(G, dG):
        y, dy = tangent_action(
            G.linear(), dG.linear(), X.ravel(order="F"), dX.ravel(order="F"), t
        )
        return np.stack([y.reshape(shape, order="F"), dy.reshape(shape, order="F")])

    def run(G, dG, independent):
        if method == "reduced":
            return krylov(G, dG)
        # Exact one-factor Frechet (reference); dense or assembled Krylov (full).
        return ring_propagate(FIRST_ORDER_PAIRS, [G, dG], [X, dX], t, independent)

    y, dy = run(full, full_d, False)
    if method == "full":
        h, dh = 0.0, 0.0
    elif method in ("triangular", "reduced"):
        r, dr = run(ref, ref_d, True)
        y -= r
        dy -= dr
        h, dh = reference()
    else:
        raise NotImplementedError(
            "Matched tangents support full, triangular and frozen reduced modes"
        )
    value = h + l[0] @ y @ l[1]
    dvalue = dh + dl[0] @ y @ l[1] + l[0] @ dy @ l[1] + l[0] @ y @ dl[1]
    return Sensitivity(value, dvalue, method, label)


def structural_sensitivity(E, A, t, v, direction, method="triangular", step=1e-5):
    """Natural-coordinate directional derivative. Reduced bases frozen during perturbation."""
    P = E.params
    d = np.asarray(direction, float)
    if d.shape != (19,):
        raise ValueError("19 natural coordinates required")
    if P.restricted_mode and d[17] != 0:
        raise ValueError("Restricted jump mean is derived, not a free direction")
    c = coefficients(P, A)
    dk = d[:10].reshape(2, 5)[:, 1]
    ds = d[:10].reshape(2, 5)[:, 2]
    da = d[:10].reshape(2, 5)[:, 0] * P.arr("s") + P.arr("kappa_p") * ds
    _a, _b = E.bases
    u, w = [x.project(p) for x, p in zip(E.bases, A.p)]
    du, dw = [
        projection_direction(x, p, k, s) for x, p, k, s in zip(E.bases, A.p, dk, ds)
    ]
    dl = tuple(
        basis_value_direction(x, vi, k, s) for x, vi, k, s in zip(E.bases, v, dk, ds)
    )
    dX = np.outer(du, w) + np.outer(u, dw)
    if A.omega in (0, 1) and not P.restricted_mode:
        full_d, _, _, dc, ref_d = endpoint_direction(E, A, d, return_coefficients=True)
        label = "analytic endpoint tangent"
    else:
        from .general import generator_direction

        full_d, _, _, dc, ref_d = generator_direction(E, A, d)
        label = "analytic canonical tangent including moving density quadrature"
    return _solve(
        E,
        A,
        t,
        v,
        full_d,
        ref_d,
        dX,
        dl,
        lambda: _ref_direction(P, c, A.p, t, np.asarray(v), dc, da, dk, [0, 0]),
        method,
        label,
    )


def argument_sensitivity(E, A, t, v, name, method="triangular"):
    P = E.params
    c = coefficients(P, A)
    a, b = E.bases
    I, J = np.eye(a.n), np.eye(b.n)
    dX = np.zeros((a.n, b.n), complex)
    dp = np.zeros(2)
    if name in ("p1", "p2"):
        dp[int(name[-1]) - 1] = 1
        dX = np.outer(a.project(A.p[0], dp[0]), b.project(A.p[1], dp[1]))
        dc = replace(
            c,
            b=np.zeros(2),
            c=np.zeros(2),
            j=0,
            cross=0,
            ell12=0,
            ell21=0,
            d12=0,
            density_weight=0,
        )
        full_d = Tensor((a.n, b.n), [])
    else:
        dc = argument_derivative(P, A, name)
        full_d = derivative_operator(E, A, name)
    ref_d = Tensor(
        (a.n, b.n),
        [
            (1, dc.b[0] * a.T + dc.c[0] * a.s * a.J, J),
            (1, I, dc.b[1] * b.T + dc.c[1] * b.s * b.J),
            (dc.j, I, J),
        ],
    )
    dl = (np.zeros(a.n), np.zeros(b.n))
    return _solve(
        E,
        A,
        t,
        v,
        full_d,
        ref_d,
        dX,
        dl,
        lambda: _ref_direction(P, c, A.p, t, np.asarray(v), dc, [0, 0], [0, 0], dp),
        method,
        "analytic argument tangent",
    )
