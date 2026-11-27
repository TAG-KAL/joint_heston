"""Analytic first/mixed second derivatives of constrained optimization chart."""

import numpy as np

from .second_order import Jet, mat, stack


def chart_jet(chart, x, d, e=None):
    x = np.asarray(x, float)
    d = np.asarray(d, float)
    e = d if e is None else np.asarray(e, float)
    if x.shape != (len(chart.names),) or d.shape != x.shape or e.shape != x.shape:
        raise ValueError("Invalid chart directions")
    a = Jet(x, e, d)
    P = chart.template
    if P.restricted_mode:
        a = stack([a[i] for i in range(17)] + [Jet(0.0), a[17]])
    kp, gap, k1, k2, s1, s2, kq1, kq2 = [a[i].exp() for i in range(8)]
    t = [a[i] for i in range(8, 14)]
    C = mat([[1, 0, 0, 0], [t[0], 1, 0, 0], [t[1], t[2], 1, 0], [t[3], t[4], t[5], 1]])
    B = C @ C.T
    D = stack([B[i, i].sqrt() for i in range(4)])
    C = B / D[:, None] / D[None, :]
    bb = C[1, 3]

    def positive_part(z):
        if z.v == 0 and (np.any(z.a[1]) or np.any(z.a[2]) or np.any(z.a[3])):
            raise ValueError("Calibration chart nondifferentiable at max kink")
        return z if z.v > 0 else Jet(0.0)

    if chart.strict_boundary:
        floor = 1 + positive_part(bb) + 1e-5
        fac = 1 + floor / (k1 + k2)
        k1 = k1 * fac
        k2 = k2 * fac
    lp, lq, sj = [a[i].exp() for i in range(14, 17)]
    mu = a[17]
    m = a[18]
    if P.restricted_mode:
        lq += positive_part(m - P.r + P.q)
        mu = (1 + (P.r - P.q - m) / lq).log() - sj * sj / 2
    out = stack(
        [
            kp,
            k1,
            s1,
            C[0, 1],
            kq1,
            kp + gap,
            k2,
            s2,
            C[2, 3],
            kq2,
            C[0, 2],
            bb,
            C[0, 3],
            C[1, 2],
            lp,
            lq,
            sj,
            mu,
            m,
        ]
    )
    return out


def chart_direction(chart, x, d):
    return chart_jet(chart, x, d, np.zeros_like(d)).a[2]
