"""Consistent direct-pricing tangents, no Fourier inversion.
Extended European claims use analytic operator, forcing, and evaluation derivatives.
Restricted chart uses an explicitly labelled operator difference fallback.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ..contracts import Barrier, Option
from .direct_operator import real_direction, source_direction
from .matched import Sensitivity, tangent_action
from .structural import basis_value_direction


def direct_sensitivity(pricer, contract, S, v, direction, step=1e-5):
    if (
        isinstance(contract, Barrier)
        or isinstance(contract, Option)
        and contract.exercise
    ):
        from .events import event_sensitivity

        return event_sensitivity(pricer, contract, S, v, direction)
    if not isinstance(contract, Option):
        raise NotImplementedError("Direct option tangent only")
    if pricer._compressors:
        raise NotImplementedError(
            "Disable reduction before direct differentiation; frozen reduced event tangent not implemented"
        )
    E = pricer.engine
    P = E.params
    d = np.asarray(direction, float)
    if d.shape != (19,) or (P.restricted_mode and d[17] != 0):
        raise ValueError("Invalid structural direction")
    if contract.maturity == 0:
        return Sensitivity(
            pricer.price(contract, S, v),
            0.0,
            "direct",
            "terminal payoff independent of structure",
        )
    stock, fun, left, right = pricer._payoff(contract)
    s = pricer.solver(stock)

    def system(s):
        G = s.generator.G
        f = s.source(left, right).ravel(order="F")
        n = G.size

        def mv(a):
            a = np.asarray(a).ravel()
            return np.r_[G.action(a[:-1]) + f * a[-1], 0.0]

        def rmv(a):
            a = np.asarray(a).ravel()
            return np.r_[G.action(a[:-1], True), f @ a[:-1]]

        return LinearOperator(
            (n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float
        ), np.r_[s.terminal(fun, left, right).coefficients.ravel(order="F"), 1.0]

    G, y = system(s)
    z = np.log(S / contract.strike)
    l1, l2 = E.evaluation(v)
    lz = s.log.values(z)
    l = np.kron(lz, np.kron(l2, l1))
    dG = real_direction(s.generator, d)
    f = source_direction(s, left, right, dG).ravel(order="F")
    n = dG.G.size

    def mv(a):
        a = np.asarray(a).ravel()
        return np.r_[dG.G.action(a[:-1]) + f * a[-1], 0.0]

    def rmv(a):
        a = np.asarray(a).ravel()
        return np.r_[dG.G.action(a[:-1], True), f @ a[:-1]]

    D = LinearOperator((n + 1, n + 1), matvec=mv, rmatvec=rmv, dtype=float)
    dy = np.zeros_like(y)
    dl1, dl2 = [
        basis_value_direction(b, vi, dk, ds)
        for b, vi, dk, ds in zip(E.bases, v, dG.dk, dG.ds)
    ]
    dl = np.kron(lz, np.kron(dl2, l1) + np.kron(l2, dl1))
    label = "analytic finite real-space tangent"
    Y, dY = tangent_action(G, D, y, dy, contract.maturity)
    scale = (
        S
        if stock
        else contract.strike
        if contract.payoff == "vanilla"
        else contract.cash
    )
    df = np.exp(-s.generator.discount * contract.maturity)
    value = scale * df * (s.anchor(z, left, right) + l @ Y[:-1])
    deriv = scale * df * (l @ dY[:-1] + dl @ Y[:-1])
    return Sensitivity(float(value), float(deriv), "direct", label)
