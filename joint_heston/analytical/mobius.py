"""C.8 scalar Möbius reference."""

import numpy as np

from ..admissibility import riccati_horizon


class ReferenceError(RuntimeError):
    pass


def scalar_matrix(alpha, b, c):
    return np.array([[b, c], [-alpha, 0]], complex)


def scalar_propagator(alpha, b, c, t):
    A = scalar_matrix(alpha, b, c)
    delta = np.sqrt(complex(b * b - 4 * alpha * c))
    x = delta * t / 2
    if abs(x) < 1e-6:
        sh = t * (1 + x * x / 6 + x**4 / 120)
    else:
        sh = 2 * np.sinh(x) / delta
    return np.exp(b * t / 2) * (np.cosh(x) * np.eye(2) + sh * (A - b / 2 * np.eye(2)))


def scalar_solution(alpha, b, c, p, t):
    if t == 0:
        return complex(p), 0j
    if all(np.imag(x) == 0 for x in (b, c, p)) and t >= riccati_horizon(
        alpha, float(np.real(b)), float(np.real(c)), float(np.real(p))
    ):
        raise ReferenceError("Real affine Riccati pole")
    # Track log continuously from zero; adaptive grid checks phase increments.
    delta = np.sqrt(complex(b * b - 4 * alpha * c))
    n = max(12, int(t * (abs(b) + abs(delta)) * 2) + 1)
    prev = None
    for _ in range(8):
        ts = np.linspace(0, t, n + 1)
        x = delta * ts / 2
        sh = (
            ts * (1 + x * x / 6 + x**4 / 120)
            if abs(delta * t) < 1e-6
            else 2 * np.sinh(x) / delta
        )
        base = np.cosh(x) - (b / 2 + alpha * p) * sh
        if not np.isfinite(base).all() or np.min(abs(base)) < 1e-13:
            raise ReferenceError("Ill-conditioned affine denominator")
        phase = np.unwrap(np.angle(base))
        logy = b * t / 2 + np.log(abs(base[-1])) + 1j * phase[-1]
        if (
            prev is not None
            and abs(logy - prev) < 1e-9
            and np.max(abs(np.diff(phase))) < 0.7
        ):
            break
        prev = logy
        n *= 2
    else:
        raise ReferenceError("Unable to track logarithm branch reliably")
    D = ((np.cosh(x[-1]) + b / 2 * sh[-1]) * p + c * sh[-1]) / base[-1]
    return D, logy


def affine(P, c, p, t):
    D = []
    C = t * c.j
    for i, f in enumerate(P.factors):
        d, l = scalar_solution(f.alpha, c.b[i], c.c[i], p[i], t)
        D.append(d)
        C -= f.k * l
    return C, np.array(D)
