"""Matched structural jets for feedback perpetuals and endogenous basis.
Full Q variance-cell transition (stock or cash numeraire), moving gamma cell
boundaries, clipping active set, and implicit stationary gains equation.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..observations.cell_jets import kron_jet, quantile_gamma_cell_jet
from ..pricing.funding_certificate import funding_rule_second
from .second_order import RING, Jet, SecondSensitivity, parameters, stack
from .variance_jets import QMomentJet


def batch_tensor_jet(ops, X, t):
    n = int(np.prod(ops[0].shape))
    shape = ops[0].shape

    def action_op(op, X, adj=False):
        Z = X.reshape(shape + (X.shape[1],), order="F")
        out = np.zeros_like(Z)
        for q, A, B in op.terms:
            if adj:
                q, A, B = np.conj(q), A.conj().T, B.conj().T
            out += float(np.real(q)) * np.einsum(
                "ia,jb,abc->ijc", A.real, B.real, Z, optimize=True
            )
        return out.reshape(n, -1, order="F")

    def action(x, adj=False):
        x = np.asarray(x)
        vector = x.ndim == 1
        A = x.reshape(4, n, -1)
        Y = np.zeros_like(A)
        for k, ps in enumerate(RING.pairs):
            for i, j in ps:
                if adj:
                    Y[j] += action_op(ops[i], A[k], True)
                else:
                    Y[k] += action_op(ops[i], A[j])
        out = Y.reshape(4 * n, -1)
        return out[:, 0] if vector else out

    G = LinearOperator(
        (4 * n, 4 * n),
        matvec=action,
        rmatvec=lambda x: action(x, True),
        matmat=action,
        rmatmat=lambda x: action(x, True),
        dtype=float,
    )
    X0 = np.vstack(X.a)
    Y = expm_multiply(t * G, X0, traceA=4 * t * float(np.real(ops[0].trace))).reshape(
        4, n, -1
    )
    return Jet.pack(Y)


def funding_transition_jet(engine, solution, d, e, mixed=None, kink_tolerance=1e-12):
    P = engine.params
    T = solution.transition
    rule = solution.rule
    M = QMomentJet(engine, parameters(P, d, e, mixed))
    a, ma, ea = quantile_gamma_cell_jet(engine.bases[0], M.a, T.edges[0])
    b, mb, eb = quantile_gamma_cell_jet(engine.bases[1], M.b, T.edges[1])
    I = kron_jet(b, a)
    L = I / I[0][None, :]
    V = stack(
        [kron_jet(Jet(np.ones(len(mb.v))), ma), kron_jet(mb, Jet(np.ones(len(ma.v))))],
        axis=1,
    )
    ops, *_ = M.operators(1.0 if rule.settlement == "linear" else 0.0)
    Y = batch_tensor_jet(ops, I, rule.interval)
    raw = L.T @ Y / (T.carry if rule.settlement == "linear" else 1.0)
    active = raw.v > 0
    if np.any(
        (abs(raw.v) <= kink_tolerance)
        & (np.maximum.reduce([abs(x) for x in raw.a[1:]]) > kink_tolerance)
    ):
        raise ValueError("Funding transition repair active set at kink")
    pos = Jet.pack([np.maximum(raw.v, 0.0), *(a * active for a in raw.a[1:])])
    A = pos / pos.sum(axis=1)[:, None]
    if not np.allclose(A.v, T.matrix, rtol=1e-8, atol=1e-10) or not np.allclose(
        V.v, T.states, rtol=1e-8, atol=1e-10
    ):
        raise ArithmeticError("Funding transition structural jet not matched")
    return Jet(T.matrix, *A.a[1:]), Jet(T.states, *V.a[1:]), (ea, eb)


def feedback_jet(pricer, c, S, V, d, e, mixed=None, quantity="price", cache=None):
    if quantity not in ("price", "funding"):
        raise ValueError("Unsupported feedback quote quantity")
    cache = {} if cache is None else cache
    key = ("feedback", c)
    if key not in cache:
        r = pricer.feedback_solution(c)
        M, W, edges = funding_transition_jet(pricer.engine, r, d, e, mixed)
        z = np.zeros(5)
        J = funding_rule_second(
            r, z, z, matrix=M, states=W, residual_tolerance=max(1e-8, 10 * c.tolerance)
        )
        B = Jet(J.basis, J.first_y, J.first_x, J.mixed)
        F = Jet(J.rates, J.rate_y, J.rate_x, J.rate_mixed)
        cache[key] = (r, B, F, edges)
    r, B, F, edges = cache[key]
    indices = []
    for i, v in enumerate(V.v):
        for k, es in enumerate(edges):
            for edge in es[1:-1]:
                if abs(v[k] - edge.v) <= 1e-10 * max(1.0, abs(v[k])) and any(
                    abs(V.a[j][i, k] - edge.a[j]) > 1e-12 for j in range(1, 4)
                ):
                    raise ValueError("Feedback valuation at moving cell boundary")
        indices.append(r.cell(v))
    return S * B[indices] if quantity == "price" else F[indices] / c.rule.interval


def feedback_structural_second(
    pricer, c, S, v, direction_x, direction_y=None, quantity="price"
):
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,):
        raise ValueError("19 natural directions required")
    out = feedback_jet(
        pricer, c, S, Jet(np.asarray([v], float)), d, e, quantity=quantity
    )[0]
    return SecondSensitivity(
        float(out.v),
        float(out.a[2]),
        float(out.a[1]),
        float(out.a[3]),
        "feedback_finite_fixed_point",
        notes="Implicit derivative of the finite stationary gains equation, with moving gamma cells and matched transition repair; fixed-point residual and continuum error are separate.",
    )
