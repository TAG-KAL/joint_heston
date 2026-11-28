"""Analytic tangent through discrete exercise and barrier event projections.
At an exercise tie the active-set derivative is a directional convention;
classical differentiability is not guaranteed. r,q and event times fixed.
"""

from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ..contracts import Barrier, Option
from ..pricing.realspace import BoundedState
from .direct_operator import real_direction, source_direction
from .matched import Sensitivity, tangent_action
from .quadrature import laguerre_rule
from .structural import basis_value_direction


def event_sensitivity(pricer, c, S, v, direction):
    if pricer._compressors:
        raise ValueError("Disable frozen reduction for event tangent")
    d = np.asarray(direction, float)
    E = pricer.engine
    if d.shape != (19,):
        raise ValueError("Expected natural direction")
    barrier = c if isinstance(c, Barrier) else None
    o = c.option if barrier else c
    if not isinstance(o, Option):
        raise TypeError("Expected Option or Barrier")
    if barrier and barrier.knock == "in":
        a = event_sensitivity(pricer, o, S, v, d)
        b = event_sensitivity(pricer, replace(barrier, knock="out"), S, v, d)
        return Sensitivity(
            a.value - b.value,
            a.derivative - b.derivative,
            "direct event",
            "analytic event tangent, in/out parity",
        )
    if barrier is None and pricer._parity(o):
        # Match pricing: call = put + offset constant in natural coordinates.
        put = event_sensitivity(pricer, replace(o, kind="put"), S, v, d)
        return Sensitivity(
            put.value + pricer.parity_offset(o, S),
            put.derivative,
            put.method,
            put.differentiation + ", put-call parity",
        )
    stock, fun, left, right = pricer._payoff(o)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
    lo = (
        None
        if not barrier or barrier.lower is None
        else np.log(barrier.lower / o.strike)
    )
    hi = (
        None
        if not barrier or barrier.upper is None
        else np.log(barrier.upper / o.strike)
    )
    dates = barrier.monitoring if barrier else ()
    x0 = np.log(S / o.strike)
    hit = 0 in dates and (
        (lo is not None and x0 <= lo) or (hi is not None and x0 >= hi)
    )

    def solve(stock, fun, left, right, scale, exercise):
        s = pricer.solver(stock)
        g = s.generator
        G = g.G
        dg = real_direction(g, d)
        N = G.size

        def propagate(st, dst, t):
            if t == 0:
                return st, dst
            f = s.source(st.left, st.right).ravel(order="F")
            df = source_direction(s, st.left, st.right, dg).ravel(order="F")

            def aug(T, f):
                def mv(x):
                    x = x.ravel()
                    return np.r_[T.action(x[:-1]) + f * x[-1], 0.0]

                def rmv(x):
                    x = x.ravel()
                    return np.r_[T.action(x[:-1], True), f @ x[:-1]]

                return LinearOperator(
                    (N + 1, N + 1), matvec=mv, rmatvec=rmv, dtype=float
                )

            Y, dY = tangent_action(
                aug(G, f),
                aug(dg.G, df),
                np.r_[st.coefficients.ravel(order="F"), 1.0],
                np.r_[dst.ravel(order="F"), 0.0],
                t,
            )
            disc = np.exp(-g.discount * t)
            return BoundedState(
                disc * Y[:-1].reshape(G.shape, order="F"),
                disc * st.left,
                disc * st.right,
            ), disc * dY[:-1].reshape(G.shape, order="F")

        def mask(st, dst):
            x, w, L = s.quadrature([z for z in (lo, hi) if z is not None])
            inside = (x > lo if lo is not None else np.ones_like(x, bool)) & (
                x < hi if hi is not None else np.ones_like(x, bool)
            )
            B = (L * (w * inside)) @ L.T
            return s.mask(st, lo, hi), np.einsum("kl,ijl->ijk", B, dst)

        def exercise_event(st, dst):
            x, w, L = s.quadrature()
            (A, wa), (B, wb) = s._grid
            dLs = []
            dws = []
            for b, dk, ds in zip(E.bases, dg.dk, dg.ds):
                q, _wq, dq, dw = laguerre_rule(max(b.n + 3, 2 * b.n), b.k, dk)
                vv = b.s * q
                dv = ds * q + b.s * dq
                dLs.append(
                    basis_value_direction(b, vv, dk, ds) + (b.D.T @ b.values(vv)) * dv
                )
                dws.append(dw)
            dA, dB = dLs
            dwa, dwb = dws

            def ev(a, b, C):
                return np.einsum("ia,jb,kc,ijk->abc", a, b, L, C, optimize=True)

            val = ev(A, B, st.coefficients) + s.anchor(x, st.left, st.right)
            dval = (
                ev(dA, B, st.coefficients) + ev(A, dB, st.coefficients) + ev(A, B, dst)
            )
            new = s.exercise(st, fun, left, right)
            inc = (
                np.maximum(fun(x) - val, 0.0)
                + s.anchor(x, st.left, st.right)
                - s.anchor(x, new.left, new.right)
            )
            dinc = np.where(fun(x) > val, -dval, 0.0)

            def project(a, b, wa, wb, inc):
                return np.einsum(
                    "ia,jb,kc,abc,a,b,c->ijk", a, b, L, inc, wa, wb, w, optimize=True
                )

            dnew = (
                dst
                + project(A, B, wa, wb, dinc)
                + project(dA, B, wa, wb, inc)
                + project(A, dB, wa, wb, inc)
                + project(A, B, dwa, wb, inc)
                + project(A, B, wa, dwb, inc)
            )
            return new, dnew

        if hit:
            return 0.0, 0.0
        st = s.terminal(fun, left, right)
        dst = np.zeros_like(st.coefficients)
        last = o.maturity
        for t in sorted(set(exercise + dates) - {0}, reverse=True):
            st, dst = propagate(st, dst, last - t)
            last = t
            if t in dates:
                st, dst = mask(st, dst)
            if t in exercise:
                st, dst = exercise_event(st, dst)
        st, dst = propagate(st, dst, last)
        l1, l2 = E.evaluation(v)
        dl1, dl2 = [
            basis_value_direction(b, z, k, s)
            for b, z, k, s in zip(E.bases, v, dg.dk, dg.ds)
        ]
        L = s.log.values(x0)

        def contract(a, b, H):
            return np.einsum("i,j,k,ijk", a, b, L, H)

        value = s.value(st, x0, v)
        deriv = (
            contract(l1, l2, dst)
            + contract(dl1, l2, st.coefficients)
            + contract(l1, dl2, st.coefficients)
        )
        if 0 in exercise and float(fun(x0)) > value:
            value = float(fun(x0))
            deriv = 0.0
        return scale * value, scale * deriv

    if o.maturity == 0:
        return Sensitivity(
            pricer.price(c, S, v), 0.0, "direct event", "terminal payoff"
        )
    val, der = solve(stock, fun, left, right, scale, o.exercise)
    if barrier and barrier.rebate:
        surv, dsurv = solve(False, lambda x: np.ones_like(x), 1.0, 1.0, 1.0, ())
        val += barrier.rebate * (np.exp(-E.params.r * o.maturity) - surv)
        der -= barrier.rebate * dsurv
    return Sensitivity(
        float(val),
        float(der),
        "direct event",
        "analytic finite active-set tangent (ties not smooth)",
    )
