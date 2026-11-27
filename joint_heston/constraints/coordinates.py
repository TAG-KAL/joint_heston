"""Admissible extended-model calibration coordinates.
The map guarantees positivity and SPD, and optionally the strict radial boundary
margin. Ordering kappa_p2 > kappa_p1 is a labeling convention, not no-arbitrage.
"""

from dataclasses import replace

import numpy as np

from ..admissibility import boundary
from ..model import Factor, normalized_correlation

NAMES = (
    "log_kappa_p1",
    "log_kappa_gap",
    "log_shape1",
    "log_shape2",
    "log_scale1",
    "log_scale2",
    "log_kappa_q1",
    "log_kappa_q2",
    "corr21",
    "corr31",
    "corr32",
    "corr41",
    "corr42",
    "corr43",
    "log_lambda_p",
    "log_lambda_q",
    "log_sigma_j",
    "mu_j_q",
    "m",
)


class Coordinates:
    def __init__(self, template, strict_boundary=False):
        self.template = template
        self.strict_boundary = strict_boundary and not template.restricted_mode
        self.names = tuple(
            "log_lambda_q_gap"
            if template.restricted_mode and n == "log_lambda_q"
            else n
            for n in NAMES
            if not (template.restricted_mode and n == "mu_j_q")
        )

    def encode(self, P):
        a, b = P.factors
        gap = b.kappa_p - a.kappa_p
        if gap <= 0:
            raise ValueError("Order factors by physical mean reversion")
        C = np.linalg.cholesky(P.C)
        C = C / np.diag(C)[:, None]
        corr = C[np.tril_indices(4, -1)]
        k = np.array([a.k, b.k])
        if self.strict_boundary:
            floor = 1 + max(P.b, 0) + 1e-5
            if k.sum() <= floor:
                raise ValueError(
                    "Strict radial chart requires combined shape above floor"
                )
            k = k * (k.sum() - floor) / k.sum()
        out = np.r_[
            np.log([a.kappa_p, gap, *k, a.s, b.s, a.kappa_q, b.kappa_q]),
            corr,
            np.log([P.lambda_p, P.lambda_q, P.sigma_j]),
            P.mu_j_q,
            P.m,
        ]
        if P.restricted_mode:
            gap_q = P.lambda_q - max(0.0, P.m - P.r + P.q)
            if gap_q <= 0:
                raise ValueError("Restricted jump intensity gap must be positive")
            out[15] = np.log(gap_q)
            return np.delete(out, 17)
        return out

    def decode(self, x):
        x = np.asarray(x, float)
        if x.shape != (len(self.names),) or not np.isfinite(x).all():
            raise ValueError("Incorrect or nonfinite coordinate vector")
        if self.template.restricted_mode:
            x = np.insert(x, 17, 0.0)
        kp, gap, k1, k2, s1, s2, kq1, kq2 = np.exp(x[:8])
        C = normalized_correlation(x[8:14])
        k = np.array([k1, k2])
        b = C[1, 3]
        if self.strict_boundary:
            k *= 1 + (1 + max(b, 0) + 1e-5) / k.sum()
        lp, lq, sj = np.exp(x[14:17])
        lq += (
            max(0.0, x[18] - self.template.r + self.template.q)
            if self.template.restricted_mode
            else 0.0
        )
        return replace(
            self.template,
            factor1=Factor.natural(kp, k[0], s1, C[0, 1], kq1),
            factor2=Factor.natural(kp + gap, k[1], s2, C[2, 3], kq2),
            a=C[0, 2],
            b=b,
            c12=C[0, 3],
            c21=C[1, 2],
            lambda_p=lp,
            lambda_q=lq,
            sigma_j=sj,
            mu_j_q=x[17],
            m=x[18],
        )

    def direction(self, x, d):
        from ..differentiation.coordinates import chart_direction

        return chart_direction(self, x, d)

    def jacobian(self, x):
        return np.column_stack([self.direction(x, d) for d in np.eye(len(self.names))])


def diagnostics(P):
    e = np.linalg.eigvalsh(P.C)
    k = P.arr("k")
    return {
        "spd_min": float(e[0]),
        "condition": float(e[-1] / e[0]),
        "boundary_certified": bool(boundary(P)),
        "strict_radial_margin": float(k.sum() - 1 - max(P.b, 0)),
        "individual_feller": tuple(k >= 1),
        "density_L2_reference": bool(k.sum() > 2),
        "factor_ordered": bool(P.factor1.kappa_p < P.factor2.kappa_p),
    }
