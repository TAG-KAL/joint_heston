"""Three diagonals of the finite one-factor canonical Laguerre generator."""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg.lapack import zgttrf, zgttrs
from scipy.sparse import diags


def ladder_coefficients(k, n):
    """Positive discrete sl(2) ladder for the N-dimensional trial space.

    Return the diagonal of K0 and the raising weights r_1,...,r_N.
    The last weight is the omitted edge. Its square is the coefficient of
    the rank-one defect in [K-,K+] = 2K0 - r_N² e_last e_last.T.
    """
    n = index(n)
    if n < 1 or not np.isfinite(k) or k <= 0:
        raise ValueError("Expected positive gamma shape and cutoff")
    modes = np.arange(n, dtype=float)
    return modes + 0.5 * k, np.sqrt((modes + 1) * (modes + k))


@dataclass(frozen=True)
class CanonicalBands:
    lower: np.ndarray
    diagonal: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_factor(cls, factor, b, c, n):
        """C.13.1, including complex transform and variance loadings."""
        n = index(n)
        if n < 1 or not np.isfinite([b, c]).all():
            raise ValueError("Expected positive cutoff and finite coefficients")
        modes = np.arange(n, dtype=float)
        _, ladder = ladder_coefficients(factor.k, n)
        raising = ladder[:-1]
        cs = c * factor.s
        return cls(
            cs * raising,
            (b + 2 * cs) * modes + cs * factor.k,
            (b + factor.kappa_p + cs) * raising,
        )

    def dense(self):
        return np.diag(self.diagonal) + np.diag(self.lower, -1) + np.diag(self.upper, 1)

    def sparse(self):
        n = len(self.diagonal)
        return diags(
            (self.lower, self.diagonal, self.upper),
            (-1, 0, 1),
            shape=(n, n),
            format="csr",
        )

    def action(self, rhs, adjoint=False):
        """Apply along the first variance axis; trailing axes form a batch."""
        x = np.asarray(rhs)
        if not x.ndim or x.shape[0] != len(self.diagonal):
            raise ValueError("Invalid tridiagonal right-hand side")
        f = x.reshape(len(self.diagonal), -1)
        lo, diag, up = self.lower, self.diagonal, self.upper
        if adjoint:
            lo, diag, up = up.conj(), diag.conj(), lo.conj()
        y = diag[:, None] * f
        y[1:] += lo[:, None] * f[:-1]
        y[:-1] += up[:, None] * f[1:]
        return y.reshape(x.shape)

    def shifted(self, shift):
        """Partial-pivoted factorization of shift I − G for repeated solves."""
        return TridiagonalShift(self, shift)


class TridiagonalShift:
    def __init__(self, bands, shift):
        if not np.isfinite(shift):
            raise ValueError("Expected a finite resolvent shift")
        n = self.n = len(bands.diagonal)
        self.bands, self.shift = bands, shift
        # SciPy GTTRF wrappers require at least three rows for their second
        # superdiagonal workspace. Identity padding leaves small systems exact.
        size = max(3, n)
        diagonal = np.ones(size, complex)
        lo, up = np.zeros((2, size - 1), complex)
        diagonal[:n] = shift - bands.diagonal
        lo[: n - 1], up[: n - 1] = -bands.lower, -bands.upper
        *self.lu, info = zgttrf(
            lo, diagonal, up, overwrite_dl=True, overwrite_d=True, overwrite_du=True
        )
        if info:
            raise np.linalg.LinAlgError(
                f"Tridiagonal factorization failed at pivot {info}"
            )

    def solve(self, rhs, trans="N"):
        x = np.asarray(rhs)
        if (
            trans not in ("N", "T", "C")
            or not x.ndim
            or x.shape[0] != self.n
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid tridiagonal solve input")
        columns = x.reshape(self.n, -1)
        padded = np.zeros((max(3, self.n), columns.shape[1]), complex, order="F")
        padded[: self.n] = columns
        y, info = zgttrs(*self.lu, padded, trans=trans, overwrite_b=True)
        if info or not np.isfinite(y).all():
            raise np.linalg.LinAlgError("Tridiagonal substitution failed")
        return y[: self.n].reshape(x.shape)

    def slogdet(self):
        """Phase and log absolute determinant from pivoted elimination."""
        pivots, swaps = self.lu[1], self.lu[-1]
        sign = (-1) ** int(np.count_nonzero(swaps != np.arange(1, len(swaps) + 1)))
        return sign * np.prod(pivots / np.abs(pivots)), np.log(np.abs(pivots)).sum()

    def resolvent00(self):
        """Lowest-mode entry by backward continued fraction, with pivoted fallback."""
        d = self.shift - self.bands.diagonal
        pivot = d[-1]
        eps = 8 * np.finfo(float).eps
        for j in range(self.n - 2, -1, -1):
            if pivot == 0 or not np.isfinite(pivot):
                break
            update = (self.bands.lower[j] / pivot) * self.bands.upper[j]
            pivot = d[j] - update
            if abs(pivot) <= eps * (abs(d[j]) + abs(update)):
                break
        else:
            if pivot != 0 and np.isfinite(pivot):
                return 1.0 / pivot
        e0 = np.zeros(self.n)
        e0[0] = 1
        return self.solve(e0)[0]
