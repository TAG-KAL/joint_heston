"""Finite tangent and Taylor jet propagation."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..model import coefficients
from ..spectral import Tensor
from .arguments import argument_derivative, derivative_operator


def argument_tangents(engine, args, tau, v, name, order=2):
    """Full finite Galerkin value/derivatives (not reference-replaced value)."""
    if order not in (1, 2):
        raise ValueError("Only order 1 or 2 supported")
    engine._check(args, tau, v)
    G = engine.operators(args)[1][0]
    D = derivative_operator(engine, args, name)
    DD = derivative_operator(engine, args, name, 2) if order == 2 else None
    sh = G.shape
    n = int(np.prod(sh))
    count = order + 1

    def mv(x):
        a = [x[i * n : (i + 1) * n].reshape(sh, order="F") for i in range(count)]
        y = [G.action(a[0]), G.action(a[1]) + D.action(a[0])]
        if order == 2:
            y.append(G.action(a[2]) + 2 * D.action(a[1]) + DD.action(a[0]))
        return np.concatenate([v.ravel(order="F") for v in y])

    def rmv(x):
        a = [x[i * n : (i + 1) * n].reshape(sh, order="F") for i in range(count)]
        y = [G.adjoint(x) for x in a]
        y[0] += D.adjoint(a[1])
        if order == 2:
            y[0] += DD.adjoint(a[2])
            y[1] += 2 * D.adjoint(a[2])
        return np.concatenate([v.ravel(order="F") for v in y])

    op = LinearOperator((count * n,) * 2, matvec=mv, rmatvec=rmv, dtype=np.complex128)
    x = np.r_[engine.initial(args.p).ravel(order="F"), np.zeros(order * n, complex)]
    y = expm_multiply(tau * op, x, traceA=tau * count * G.trace)
    l1, l2 = engine.evaluation(v)
    return tuple(
        l1 @ y[i * n : (i + 1) * n].reshape(sh, order="F") @ l2 for i in range(count)
    )


def log_cumulants(value, first, second):
    return first / value, second / value - (first / value) ** 2


def return_jet(engine, args, tau, v, order=4):
    """Pure return derivatives of the full finite transform to arbitrary order.
    Remove scalar jump exponent; continuous generator has degree <=2 in z.
    Restore the scalar exponential via Taylor convolution, including jump moments.
    Returns ordinary (not factorial-scaled) derivatives.
    """
    from math import factorial

    if order < 0:
        raise ValueError("Negative derivative order")
    engine._check(args, tau, v)
    P = engine.params
    C = coefficients(P, args)
    G = engine.operators(args)[1][0]
    sh = G.shape
    n = int(np.prod(sh))
    I, J = np.eye(sh[0]), np.eye(sh[1])
    ops = [Tensor(sh, G.terms + [(-C.j, I, J)])]
    for k in (1, 2):
        D = derivative_operator(engine, args, "z", k)
        c = argument_derivative(P, args, "z", k)
        ops.append(
            Tensor(
                sh, [(q / factorial(k), a, b) for q, a, b in D.terms + [(-c.j, I, J)]]
            )
        )
    count = order + 1

    def mv(x):
        a = [x[i * n : (i + 1) * n].reshape(sh, order="F") for i in range(count)]
        return np.concatenate(
            [
                sum(
                    (ops[j].action(a[i - j]) for j in range(min(i, 2) + 1)),
                    np.zeros(sh, complex),
                ).ravel(order="F")
                for i in range(count)
            ]
        )

    def rmv(x):
        a = [x[i * n : (i + 1) * n].reshape(sh, order="F") for i in range(count)]
        return np.concatenate(
            [
                sum(
                    (
                        ops[j].adjoint(a[i + j])
                        for j in range(min(count - i - 1, 2) + 1)
                    ),
                    np.zeros(sh, complex),
                ).ravel(order="F")
                for i in range(count)
            ]
        )

    op = LinearOperator((count * n,) * 2, matvec=mv, rmatvec=rmv, dtype=np.complex128)
    x = np.r_[engine.initial(args.p).ravel(order="F"), np.zeros(order * n, complex)]
    y = expm_multiply(tau * op, x, traceA=tau * count * ops[0].trace)
    l1, l2 = engine.evaluation(v)
    cont = np.array(
        [l1 @ y[i * n : (i + 1) * n].reshape(sh, order="F") @ l2 for i in range(count)]
    )
    sj = P.sigma_j**2
    w = args.omega
    AJ = 1 - 2 * sj * args.xi
    BJ = args.z + w * P.mu_j_q / sj
    J0 = np.exp(
        (1 - w) * np.log(P.lambda_p)
        + w * np.log(P.lambda_q)
        - 0.5 * np.log(complex(AJ))
        + sj * BJ**2 / (2 * AJ)
        - w * P.mu_j_q**2 / (2 * sj)
    )
    aa = sj * BJ / AJ
    bb = sj / (2 * AJ)
    jseries = np.zeros(count, complex)
    jseries[0] = C.j
    f = np.zeros(count, complex)
    f[0] = 1
    for k in range(1, count):
        f[k] = (aa * f[k - 1] + (2 * bb * f[k - 2] if k >= 2 else 0)) / k
        jseries[k] = J0 * f[k]
    if order >= 1:
        jseries[1] += P.m - w * P.premium
    e = np.zeros(count, complex)
    e[0] = np.exp(tau * C.j)
    for k in range(1, count):
        e[k] = tau * sum(j * jseries[j] * e[k - j] for j in range(1, k + 1)) / k
    return np.array(
        [
            factorial(i) * sum(cont[j] * e[i - j] for j in range(i + 1))
            for i in range(count)
        ]
    )
