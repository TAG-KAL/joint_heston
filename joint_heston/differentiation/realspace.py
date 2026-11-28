"""Consistent direct-pricing tangents, no Fourier inversion.
Extended European claims use analytic operator, forcing, and evaluation derivatives.
Restricted chart uses an explicitly labelled operator difference fallback.
"""

from dataclasses import replace

import numpy as np

from ..contracts import Barrier, Option
from ..numerics.taylor import FIRST_ORDER_PAIRS, taylor_action
from .direct_operator import real_direction, source_direction
from .matched import Sensitivity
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
    if pricer._parity(contract):
        # Match pricing: call = put + offset constant in natural coordinates.
        put = direct_sensitivity(pricer, replace(contract, kind="put"), S, v, d)
        return replace(put, value=put.value + pricer.parity_offset(contract, S))
    stock, fun, left, right = pricer._payoff(contract)
    s = pricer.solver(stock)

    y = np.r_[s.terminal(fun, left, right).coefficients.ravel(order="F"), 1.0]
    z = np.log(S / contract.strike)
    l1, l2 = E.evaluation(v)
    lz = s.log.values(z)
    l = np.kron(lz, np.kron(l2, l1))
    dG = real_direction(s.generator, d)
    ops = (s.generator.G, dG.G)
    sources = (
        s.source(left, right).ravel(order="F"),
        source_direction(s, left, right, dG).ravel(order="F"),
    )
    dl1, dl2 = [
        basis_value_direction(b, vi, dk, ds)
        for b, vi, dk, ds in zip(E.bases, v, dG.dk, dG.ds)
    ]
    dl = np.kron(lz, np.kron(dl2, l1) + np.kron(l2, dl1))
    label = "analytic finite real-space tangent"
    seed = np.stack((y, np.zeros_like(y)))
    contour = s.generator.contour_components(
        seed[:, :-1, None],
        contract.maturity,
        sources=np.stack(sources)[:, :, None],
        ops=ops,
        pairs=FIRST_ORDER_PAIRS,
    )
    if contour is not None:
        Y, dY = contour[:, :, 0]
    else:
        augmented = taylor_action(
            FIRST_ORDER_PAIRS,
            seed,
            contract.maturity,
            [bool(op.groups) or np.any(f) for op, f in zip(ops, sources)],
            lambda i, dense: ops[i].affine_operator(sources[i], dense),
            ops[0].trace,
        )
        Y, dY = augmented[:, :-1]
    scale = (
        S
        if stock
        else contract.strike
        if contract.payoff == "vanilla"
        else contract.cash
    )
    df = np.exp(-s.generator.discount * contract.maturity)
    value = scale * df * (s.anchor(z, left, right) + l @ Y)
    deriv = scale * df * (l @ dY + dl @ Y)
    return Sensitivity(float(value), float(deriv), "direct", label)
