"""Independent radial-angular quadrature for singular density multiplication.
Dense validation only; Laplace separation remains primary matrix-free operator.
"""

import numpy as np
from scipy.special import gammaln, roots_genlaguerre, roots_jacobi


def radial_density_matrix(P, bases, angular_nodes=48, max_entries=2_000_000):
    a, b = bases
    n = a.n * b.n
    if n * n > max_entries:
        raise ValueError("Dense radial projection exceeds budget")
    if P.premium == 0:
        return np.zeros((n, n))
    ks = a.k + b.k
    if ks <= 1:
        raise ValueError("Inverse potential matrix elements not integrable")
    _, _, _, M, H = P.density_matrices
    out = np.zeros((n, n))
    nr = a.n + b.n - 1
    for A, shift in ((2 * P.premium * M, 0), (P.premium**2 * H, 1)):
        T, wt = roots_genlaguerre(nr, ks - 1 - shift)
        wt = wt * np.exp(-gammaln(ks))
        # integrate diagonal numerators via original beta, cross via shifted beta
        for i, j in ((0, 0), (1, 1), (0, 1)):
            if A[i, j] == 0:
                continue
            ex1 = 1 if i == j == 0 else 0.5 if i != j else 0
            ex2 = 1 - ex1
            y, wy = roots_jacobi(angular_nodes, b.k - 1 + ex2, a.k - 1 + ex1)
            u = (y + 1) / 2
            wy = wy * np.exp(gammaln(ks) - gammaln(a.k) - gammaln(b.k) - ks * np.log(2))
            for x, w in zip(u, wy):
                d = a.s * x + b.s * (1 - x)
                l1 = a.values(a.s * T * x)
                l2 = b.values(b.s * T * (1 - x))
                L = np.einsum("it,jt->ijt", l1, l2).reshape(n, len(T), order="F")
                fac = (
                    (2 if i != j else 1)
                    * A[i, j]
                    * a.s**ex1
                    * b.s**ex2
                    / d ** (1 + shift)
                )
                out += w * fac * (L * wt) @ L.T
    return (out + out.T) / 2
