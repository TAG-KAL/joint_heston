"""Seed-anchored Gaussian–Laguerre recurrence and tail transfer (C.13.15–17)."""

from dataclasses import dataclass
from math import factorial
from operator import index

import numpy as np
from scipy.linalg.lapack import dgbtrf, dgbtrs
from scipy.special import erfcx, ndtr


@dataclass(frozen=True)
class GaussianRecurrenceDiagnostics:
    """Absolute prefix diagnostics in units of sigma**derivative_order."""

    cutoff: int
    tail_bound: tuple
    seed_residual: tuple
    refinement_change: tuple
    roundoff_correction: tuple


# For each derivative of a product, (derivative of first factor,
# derivative of second factor, multiplicity), excluding the base first factor.
# Columns are the ordinary derivatives 1, mu, sigma, mu-mu, mu-sigma, sigma-sigma.
_PRODUCT = (
    (),
    ((1, 0, 1),),
    ((2, 0, 1),),
    ((3, 0, 1), (1, 1, 2)),
    ((4, 0, 1), (1, 2, 1), (2, 1, 1)),
    ((5, 0, 1), (2, 2, 2)),
)


def truncated_laplace_scores(F, z, m, g0):
    """Dimensionless Gaussian parameter derivatives of the half-line Laplace transform."""
    d1 = g0 - z * F
    d2 = -m * g0 - z * d1
    d3 = (m * m - 1) * g0 - z * d2
    d4 = (3 * m - m**3) * g0 - z * d3
    # Near z=0 the heat-equation terms d4 and d2 cancel to first
    # order at zero mean. Collect powers of z before extracting sigma².
    scale_hessian = np.where(
        abs(z) < 1, z * z * (F + d2) + m * (2 - m * m - z * m) * g0, d4 + d2
    )
    moments = np.stack((F, d1, d2, d2, d3, scale_hessian), axis=1)
    # Large Cayley arguments cause cancellation in repeated F derivatives.
    # Integrate the first five monomials in the endpoint asymptotic series.
    a = z - m
    far = (a.real >= 0) & (abs(a) > 12)
    if np.any(far):
        a = a[far]
        integrals = []
        for j in range(5):
            term = factorial(j) / a ** (j + 1)
            total = term.copy()
            for k in range(1, 30):
                term *= -(j + 2 * k) * (j + 2 * k - 1) / (2 * k * a * a)
                total += term
            integrals.append(g0 * total)
        i0, i1, i2, i3, i4 = integrals
        dm = i1 - m * i0
        dmm = i2 - 2 * m * i1 + (m * m - 1) * i0
        dm3 = i3 - 3 * m * i2 + (3 * m * m - 3) * i1 + (3 * m - m**3) * i0
        ds2 = (
            i4
            - 4 * m * i3
            + (6 * m * m - 5) * i2
            + (10 * m - 4 * m**3) * i1
            + (m**4 - 5 * m * m + 2) * i0
        )
        moments[far] = np.stack((i0, dm, dmm, dmm, dm3, ds2), axis=1)
    return moments


def _seed_scores(c0, z, mean, density):
    """Ordinary Gaussian scores from the first four centered moments in sigma units."""
    if z - mean > 12:
        # The endpoint expansion avoids cancellation in the forward moment recursion.
        return truncated_laplace_scores(np.array([c0]), np.array([z]), mean, density)[0]
    moments = [c0, density - z * c0]
    for j in range(2, 5):
        moments.append(
            -z * moments[-1] + (j - 1) * moments[-2] + (-mean) ** (j - 1) * density
        )
    _, m1, m2, m3, m4 = moments
    # Collect the analytically cancelling terms before subtracting near z=0.
    d2 = -z * m1 - mean * density
    dss = (
        (z * z * m2 + mean * (2 - mean * mean - z * mean) * density)
        if z < 1
        else m4 - 5 * m2 + 2 * c0
    )
    return np.array([c0, m1, d2, d2, m3 - 3 * m1, dss])


def _initial_data(scale, mu, sigma, derivatives, tol=5e-13):
    """Exact seed and derivatives at fixed local parameter units (sigma, sigma)."""
    # Keep the exponential seed and recurrence parameters accurate even when
    # the seed is far below the size of the requested high-order coefficients.
    scale, mu, sigma = map(np.longdouble, (scale, mu, sigma))
    width, mean = scale * sigma, mu / sigma
    z = width / 2
    density = np.exp(-0.5 * mean**2) / np.sqrt(2 * np.pi)
    if z >= mean:
        c0 = np.sqrt(np.pi / 2) * density * erfcx(float((z - mean) / np.sqrt(2)))
    else:
        c0 = np.exp((z**2 - scale * mu) / 2) * ndtr(float(mean - z))
    b0 = width * density
    p = width * z - scale * mu
    q = width * z + scale * mu
    probability = ndtr(float(mean))
    # The first RHS is proportional to c0. An underflowed anchor could
    # generate an all-zero prefix even when a far-shifted mark has mass one.
    if c0 < np.finfo(float).tiny and np.sqrt(26 * probability) > tol:
        raise ArithmeticError("Gaussian recurrence seed is too small for banded LU")
    if not derivatives:
        return tuple(np.array([a]) for a in (c0, p, q, b0, probability))
    seed = _seed_scores(c0, z, mean, density)
    pp = np.array([p, -width, width**2, 0.0, 0.0, width**2])
    qq = np.array([q, width, width**2, 0.0, 0.0, width**2])
    omitted = b0 * np.array(
        [
            1,
            -mean,
            1 + mean**2,
            mean**2 - 1,
            mean * (1 - mean**2),
            mean**2 * (mean**2 - 1),
        ]
    )
    # Cauchy–Schwarz applied on Y>0 to the six Gaussian score polynomials.
    # In these units the last polynomial is He_4 + He_2, of squared norm 26.
    bounds = np.sqrt(probability * np.array([0.0, 1, 2, 2, 6, 26]))
    bounds[0] = probability
    return seed, pp, qq, omitted, bounds


def _boundary_problem(cutoff, count, seed, p, q, omitted, bounds, tol):
    n = np.arange(1, cutoff, dtype=float)
    bands = np.zeros((6, cutoff - 1), order="F")
    bands[2, 1:] = -n[1:]
    bands[3] = 3 * n + 1 + p[0]
    bands[4, :-1] = 1 - 3 * n[1:] + q[0]
    bands[5, :-2] = n[2:] - 1
    factors, pivots, info = dgbtrf(bands, 2, 1, overwrite_ab=True)
    if info:
        raise ArithmeticError("Singular Gaussian recurrence boundary problem")

    # Last axis carries the solution with c_L=0 and the response to c_L=1.
    # Both use identical pivots at every derivative order.
    columns = len(seed)
    c = np.zeros((cutoff, columns, 2), dtype=np.longdouble)
    n = n.astype(np.longdouble)
    diagonal = (3 * n + 1 + p[0])[:, None]
    lower = (1 - 3 * n[1:] + q[0])[:, None]
    last_correction = np.zeros(columns)
    c[0, :, 0] = seed
    for start, stop in ((0, 1), (1, 3), (3, 6)):
        if start >= columns:
            break
        rhs = np.zeros((cutoff - 1, stop - start, 2), dtype=np.longdouble)
        rhs[0] -= (q[0] - 2) * c[0, start:stop]
        rhs[1] -= c[0, start:stop]
        if start == 0:
            rhs[-1, 0, 1] = cutoff
        for j in range(start, stop):
            for a, b, multiplicity in _PRODUCT[j]:
                rhs[:, j - start] -= multiplicity * (p[a] * c[1:, b] + q[a] * c[:-1, b])
        # Refine against the recurrence before its diagonals were rounded to
        # binary64. Roundoff in those diagonals matters for narrow jump laws.
        flat_rhs = rhs.reshape(cutoff - 1, -1)
        residual = flat_rhs
        solution = np.zeros_like(flat_rhs)
        for refinement in range(4):
            update, info = dgbtrs(factors, 2, 1, np.asarray(residual, float), pivots)
            if info or not np.isfinite(update).all():
                raise ArithmeticError("Gaussian recurrence band substitution failed")
            solution += update
            if refinement:
                correction = np.abs(update[: max(1, count - 1)]).max(axis=0)
                last_correction[start:stop] = correction.reshape(stop - start, 2).max(
                    axis=1
                )
                if np.all(correction <= tol / 8):
                    break
            residual = flat_rhs - diagonal * solution
            residual[1:] -= lower * solution[:-1]
            residual[2:] -= (n[2:] - 1)[:, None] * solution[:-2]
            residual[:-1] += n[1:, None] * solution[1:]
        c[1:, start:stop] = solution.reshape(rhs.shape)

    values, transfer = c[:count, :, 0], np.abs(c[:count, :, 1])
    tail = transfer[:, :1] * bounds
    residual = c[1, :, 0] - (1 + p[0]) * seed + omitted
    for j in range(1, columns):
        for a, b, multiplicity in _PRODUCT[j]:
            tail[:, j] += multiplicity * transfer[:, a] * bounds[b]
            residual[j] -= multiplicity * p[a] * seed[b]
    return values.copy(), tail.max(axis=0), np.abs(residual), last_correction


def _hopeless(old, old_cutoff, new, cutoff, max_cutoff, tol):
    """Whether the observed decay of the exact-arithmetic bounds cannot reach tol.

    Convergent laws decay at least geometrically in L and usually faster, so
    extrapolating the last two bounds as A exp(-c L) to the largest auxiliary
    cutoff is optimistic. A nondecreasing bound is reported hopeless at once.
    """
    if new <= tol:
        return False
    if old <= new:
        return True
    rate = np.log(old / new) / (cutoff - old_cutoff)
    return np.log(new / tol) > rate * (max_cutoff - cutoff)


def gaussian_banded_half(
    count, scale, mu, sigma, *, tol=5e-13, derivatives=False, max_cutoff=8192
):
    """Compute the positive half-line Gaussian–Laguerre prefix without a grid.

    Returns (coefficients, diagnostics). The coefficient matrix has one or six
    columns in physical units. Tail-transfer bounds apply in exact arithmetic.
    Each dimensionless value or score must also pass the unused row n=0 and
    the prefix-change check before the result is returned. Raises ArithmeticError
    if the available auxiliary cutoffs do not meet these checks.
    """
    count, max_cutoff = index(count), index(max_cutoff)
    if (
        count < 1
        or max_cutoff < 3
        or not np.isfinite([scale, mu, sigma, tol]).all()
        or min(scale, sigma, tol) <= 0
        or tol >= 1
    ):
        raise ValueError("Invalid Gaussian recurrence parameters or controls")
    previous = last_bound = last_cutoff = None
    # Leave room for a second solve even if the caller requests a small budget.
    cutoff = min(max(32, count + 16), max(count + 1, 3, max_cutoff // 2))
    if cutoff >= max_cutoff:
        raise ArithmeticError(
            "Auxiliary cutoff leaves no room to refine the requested prefix"
        )
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            data = _initial_data(scale, mu, sigma, derivatives, tol)
            while True:
                values, tail, residual, correction = _boundary_problem(
                    cutoff, count, *data, tol
                )
                if previous is not None:
                    change = np.max(np.abs(values - previous), axis=0)
                    if np.all(
                        np.maximum.reduce([tail, residual, change, correction]) <= tol
                    ):
                        if derivatives:
                            values[:, 1:] /= sigma
                            values[:, 3:] /= sigma
                        return np.asarray(values, float), GaussianRecurrenceDiagnostics(
                            cutoff,
                            tuple(map(float, tail)),
                            tuple(map(float, residual)),
                            tuple(map(float, change)),
                            tuple(correction),
                        )
                if cutoff == max_cutoff:
                    break
                bound = max(tail.max(), residual.max())
                if previous is not None and _hopeless(
                    last_bound, last_cutoff, bound, cutoff, max_cutoff, tol
                ):
                    # Narrow displaced marks leave the tail transfer O(1) at
                    # every cutoff. Stop doubling instead of solving to 8192.
                    break
                previous, last_bound, last_cutoff = values, bound, cutoff
                cutoff = min(2 * cutoff, max_cutoff)
    except (FloatingPointError, OverflowError) as exc:
        raise ArithmeticError(
            "Gaussian recurrence exceeded floating-point range"
        ) from exc
    raise ArithmeticError(
        f"Gaussian recurrence checks failed at cutoff {cutoff} "
        f"(tail {max(tail):.3g}, seed {max(residual):.3g}, "
        f"refinement {max(change):.3g}, roundoff {max(correction):.3g})"
    )
