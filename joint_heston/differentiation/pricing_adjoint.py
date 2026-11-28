"""Matrix-free shared-trajectory adjoint for a scalar European portfolio/quote loss.
The log payoff generator, anchor source and moving evaluation basis are the
same as in direct pricing. Time integral refinement is empirical.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import simpson
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..contracts import Option
from .direct_operator import real_direction, source_direction
from .structural import basis_value_direction


@dataclass(frozen=True)
class PricingAdjoint:
    value: float
    gradient: np.ndarray
    refinement_change: float
    status: str
    groups: int
    notes: str = "Analytic finite operator derivative; time-adjoint integration refinement, not continuum certification."


def european_adjoint(
    pricer, queries, weights, directions, time_nodes=9, atol=1e-7, rtol=1e-5
):
    """queries = [(Option, spot, variance), ...]; gradient of sum(weights*price).
    Reuses one forward/adjoint trajectory per normalized payoff/maturity group.
    Directions are real 19-dimensional natural-coordinate vectors.
    """
    if pricer._compressors or pricer.engine.params.restricted_mode:
        raise NotImplementedError(
            "Adjoint supports extended uncompressed direct solver"
        )
    dirs = np.atleast_2d(np.asarray(directions, float))
    qs = list(queries)
    w = np.asarray(weights, float)
    if (
        dirs.shape[1] != 19
        or w.shape != (len(qs),)
        or time_nodes < 3
        or time_nodes % 2 == 0
    ):
        raise ValueError("Invalid adjoint controls")
    groups = {}
    val = 0.0
    for (o, S, v), wt in zip(qs, w):
        if not isinstance(o, Option) or o.exercise:
            raise ValueError("European queries only")
        val += wt * pricer.price(o, S, v)
        if pricer._parity(o):
            # Call = put + constant parity offset; differentiate the put.
            o = replace(o, kind="put")
        if o.maturity > 0:
            groups.setdefault((o.kind, o.payoff, o.maturity), []).append((o, S, v, wt))
    E = pricer.engine
    grad = np.zeros(len(dirs))
    coarse = np.zeros(len(dirs))
    for (_, _, T), records in groups.items():
        o = records[0][0]
        stock, fun, left, right = pricer._payoff(o)
        s = pricer.solver(stock)
        G = s.generator.G
        F = s.source(left, right).ravel(order="F")
        n = G.size

        def mv(x, G=G, F=F):
            x = np.asarray(x).ravel()
            return np.r_[G.action(x[:-1]) + F * x[-1], 0.0]

        def rmv(x, G=G, F=F):
            x = np.asarray(x).ravel()
            return np.r_[G.action(x[:-1], True), F @ x[:-1]]

        A = LinearOperator((n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float)
        initial = np.r_[s.terminal(fun, left, right).coefficients.ravel(order="F"), 1.0]
        g = np.zeros(n + 1)
        entries = []
        df = np.exp(-s.generator.discount * T)
        for o, S, v, wt in records:
            x = np.log(S / o.strike)
            lz = s.log.values(x)
            l1, l2 = E.evaluation(v)
            scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
            fac = wt * scale * df
            g[:-1] += fac * np.kron(lz, np.kron(l2, l1))
            entries.append((v, lz, l1, l2, fac))
        count = 2 * time_nodes - 1
        times = np.linspace(0, T, count)
        Y = expm_multiply(A, initial, start=0, stop=T, num=count, traceA=G.trace)
        L = expm_multiply(A.H, g, start=0, stop=T, num=count, traceA=G.trace)[::-1]
        for i, d in enumerate(dirs):
            dg = real_direction(s.generator, d)
            fd = source_direction(s, left, right, dg).ravel(order="F")
            f = np.array(
                [l[:-1] @ (dg.G.action(y[:-1]) + fd * y[-1]) for y, l in zip(Y, L)]
            )
            boundary = 0.0
            for v, lz, l1, l2, fac in entries:
                dl1, dl2 = [
                    basis_value_direction(b, vi, dk, ds)
                    for b, vi, dk, ds in zip(E.bases, v, dg.dk, dg.ds)
                ]
                dl = np.kron(lz, np.kron(dl2, l1) + np.kron(l2, dl1))
                boundary += fac * (dl @ Y[-1, :-1])
            grad[i] += boundary + simpson(f, x=times)
            coarse[i] += boundary + simpson(f[::2], x=times[::2])
    err = float(np.max(abs(grad - coarse))) if len(grad) else 0.0
    ok = np.all(abs(grad - coarse) <= atol + rtol * abs(grad))
    return PricingAdjoint(
        float(val),
        grad,
        err,
        "REFINEMENT_TOLERANCE_MET" if ok else "ADJOINT_QUADRATURE_UNVERIFIED",
        len(groups),
    )
