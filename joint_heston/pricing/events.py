"""General event-schedule pricing, using one shared direct spectral solver."""

import numpy as np

from ..contracts.events import CashFlow, ExerciseEvent


def price_claim(pricer, claim, S, v):
    solver = pricer.options.solver(False)
    st = solver.terminal_state(claim.terminal, claim.left, claim.right, claim.breaks)
    last = claim.maturity
    x = np.log(S / claim.reference)
    # Same-date events are listed in forward settlement order; backwards apply reverse.
    for event in sorted(
        enumerate(claim.events), key=lambda p: (p[1].time, p[0]), reverse=True
    ):
        e = event[1]
        st = solver.propagate(st, last - e.time)
        last = e.time
        if isinstance(e, CashFlow):
            inc = solver.terminal_state(e.payoff, e.left, e.right, e.breaks)
            st = type(st)(
                st.coefficients + inc.coefficients,
                st.left + inc.left,
                st.right + inc.right,
            )
        elif isinstance(e, ExerciseEvent):
            st = solver.event_projection(
                st,
                lambda a, b, x, h, e=e: np.maximum(e.payoff(a, b, x), h),
                max(st.left, e.left),
                max(st.right, e.right),
                e.breaks,
            )
        else:
            st = solver.event_projection(st, e.transform, e.left, e.right, e.breaks)
    return solver.value(solver.propagate(st, last), x, v)
